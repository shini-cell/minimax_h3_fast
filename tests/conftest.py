"""Shared pytest fixtures and lightweight ComfyUI stubs for standalone unit tests."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from enum import Enum
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _install_comfy_stubs() -> None:
    """Install minimal ComfyUI module stubs only when absent from sys.modules."""

    def _ensure_pkg(name: str) -> ModuleType:
        if name in sys.modules:
            return sys.modules[name]
        mod = ModuleType(name)
        mod.__path__ = []
        sys.modules[name] = mod
        if "." in name:
            parent_name, attr = name.rsplit(".", 1)
            parent = _ensure_pkg(parent_name)
            if not hasattr(parent, attr):
                setattr(parent, attr, mod)
        return mod

    def _ensure_mod(name: str) -> ModuleType:
        if name in sys.modules:
            return sys.modules[name]
        mod = ModuleType(name)
        sys.modules[name] = mod
        if "." in name:
            parent_name, attr = name.rsplit(".", 1)
            parent = _ensure_pkg(parent_name)
            if not hasattr(parent, attr):
                setattr(parent, attr, mod)
        return mod

    # ---- comfy_api.latest ----
    if "comfy_api.latest" not in sys.modules:
        _ensure_pkg("comfy_api")
        latest = _ensure_pkg("comfy_api.latest")
        io_mod = _ensure_mod("comfy_api.latest.io")
        ui_mod = _ensure_mod("comfy_api.latest.ui")

        class FolderType(str, Enum):
            input = "input"
            output = "output"
            temp = "temp"

        class UploadType(str, Enum):
            image = "image_upload"
            audio = "audio_upload"
            video = "video_upload"
            model = "file_upload"

        class Hidden(str, Enum):
            unique_id = "UNIQUE_ID"
            prompt = "PROMPT"
            extra_pnginfo = "EXTRA_PNGINFO"
            dynprompt = "DYNPROMPT"

        class NumberDisplay(str, Enum):
            number = "number"
            slider = "slider"

        class _IOItem:
            def __init__(self, io_type: str, id: str | None = None, **kwargs: Any):
                self.io_type = io_type
                self.id = id
                self.display_name = kwargs.get("display_name", id)
                for k, v in kwargs.items():
                    setattr(self, k, v)

            def get_io_type(self) -> str:
                return self.io_type

        def _make_io_type(type_name: str, io_type: str):
            class _Input(_IOItem):
                def __init__(self, id: str, *args: Any, **kwargs: Any):
                    if args and type_name == "Combo" and "options" not in kwargs:
                        kwargs["options"] = args[0]
                    super().__init__(io_type, id=id, **kwargs)

            class _Output(_IOItem):
                def __init__(self, id: str | None = None, *args: Any, **kwargs: Any):
                    super().__init__(io_type, id=id, **kwargs)

            return type(
                type_name,
                (),
                {"io_type": io_type, "Input": _Input, "Output": _Output},
            )

        class _TemplatePrefix:
            def __init__(self, input: Any, prefix: str, min: int = 1, max: int = 10):
                self.input = input
                self.prefix = prefix
                self.min = min
                self.max = max

        class _TemplateNames:
            def __init__(self, input: Any, names: list[str], min: int = 1):
                self.input = input
                self.names = names
                self.min = min

        Autogrow = _make_io_type("Autogrow", "COMFY_AUTOGROW_V3")
        Autogrow.TemplatePrefix = _TemplatePrefix
        Autogrow.TemplateNames = _TemplateNames

        class Schema:
            def __init__(
                self,
                node_id: str,
                display_name: str | None = None,
                category: str = "sd",
                inputs: list[Any] | None = None,
                outputs: list[Any] | None = None,
                hidden: list[Any] | None = None,
                description: str = "",
                search_aliases: list[str] | None = None,
                is_input_list: bool = False,
                is_output_node: bool = False,
                **kwargs: Any,
            ):
                self.node_id = node_id
                self.display_name = display_name
                self.category = category
                self.inputs = inputs if inputs is not None else []
                self.outputs = outputs if outputs is not None else []
                self.hidden = hidden if hidden is not None else []
                self.description = description
                self.search_aliases = search_aliases if search_aliases is not None else []
                self.is_input_list = is_input_list
                self.is_output_node = is_output_node
                for k, v in kwargs.items():
                    setattr(self, k, v)

        class NodeOutput:
            def __init__(self, *args: Any, ui: Any = None, expand: Any = None, block_execution: str | None = None):
                self.args = args
                self.ui = ui
                self.expand = expand
                self.block_execution = block_execution

            @property
            def result(self):
                return self.args if len(self.args) > 0 else None

            def __getitem__(self, index: int) -> Any:
                return self.args[index]

        class ComfyNode:
            hidden: Any = None

            @classmethod
            def define_schema(cls) -> Schema:
                raise NotImplementedError

            @classmethod
            def execute(cls, **kwargs: Any) -> NodeOutput:
                raise NotImplementedError

        io_mod.FolderType = FolderType
        io_mod.UploadType = UploadType
        io_mod.Hidden = Hidden
        io_mod.NumberDisplay = NumberDisplay
        io_mod.Schema = Schema
        io_mod.NodeOutput = NodeOutput
        io_mod.ComfyNode = ComfyNode
        io_mod.Autogrow = Autogrow
        for _name, _io_str in [
            ("AnyType", "*"),
            ("Combo", "COMBO"),
            ("MultiCombo", "COMBO"),
            ("Boolean", "BOOLEAN"),
            ("Int", "INT"),
            ("Float", "FLOAT"),
            ("String", "STRING"),
            ("Image", "IMAGE"),
            ("Mask", "MASK"),
            ("Audio", "AUDIO"),
            ("Vae", "VAE"),
            ("Clip", "CLIP"),
            ("Model", "MODEL"),
            ("Conditioning", "CONDITIONING"),
            ("Latent", "LATENT"),
        ]:
            setattr(io_mod, _name, _make_io_type(_name, _io_str))

        class SavedResult(dict):
            def __init__(self, filename: str, subfolder: str, type: FolderType | str):
                type_val = type.value if isinstance(type, Enum) else type
                super().__init__(filename=filename, subfolder=subfolder, type=type_val)

            @property
            def filename(self) -> str:
                return self["filename"]

            @property
            def subfolder(self) -> str:
                return self["subfolder"]

            @property
            def type(self) -> FolderType:
                return FolderType(self["type"])

        class PreviewVideo:
            def __init__(self, values: list[SavedResult | dict], **kwargs: Any):
                self.values = values

            def as_dict(self) -> dict:
                return {"images": self.values, "animated": (True,)}

        class PreviewImage:
            def __init__(self, values: Any, **kwargs: Any):
                self.values = values

        ui_mod.SavedResult = SavedResult
        ui_mod.PreviewVideo = PreviewVideo
        ui_mod.PreviewImage = PreviewImage

        class ComfyExtension:
            async def on_load(self) -> None:
                pass

            async def get_node_list(self) -> list[type]:
                return []

        latest.io = io_mod
        latest.IO = io_mod
        latest.ui = ui_mod
        latest.UI = ui_mod
        latest.ComfyExtension = ComfyExtension

    # ---- comfy.* ----
    if "comfy" not in sys.modules:
        import torch

        _ensure_pkg("comfy")
        mm = _ensure_mod("comfy.model_management")
        mm.intermediate_device = lambda: torch.device("cpu")
        mm.get_torch_device = lambda: torch.device("cpu")
        mm.load_model_gpu = lambda *a, **kw: None
        mm.throw_exception_if_processing_interrupted = lambda: None
        mm.soft_empty_cache = lambda *a, **kw: None
        mm.free_memory = lambda *a, **kw: None
        mm.get_free_memory = lambda *a, **kw: 8 * 1024**3

        utils = _ensure_mod("comfy.utils")

        class _ProgressBar:
            def __init__(self, total: int):
                self.total = total
                self.current = 0

            def update(self, n: int = 1) -> None:
                self.current += n

            def update_absolute(self, value: int, total: int | None = None) -> None:
                self.current = value

        utils.ProgressBar = _ProgressBar
        utils.common_upscale = lambda samples, width, height, upscale_method, crop: samples

        ops = _ensure_mod("comfy.ops")
        ops.cast_to_input = lambda weight, inp, non_blocking=False: weight.to(device=inp.device, dtype=inp.dtype)

        for mod_name in (
            "comfy.audio",
            "comfy.nested_tensor",
            "comfy.quant_ops",
        ):
            _ensure_mod(mod_name)

        mp_mod = _ensure_mod("comfy.model_prefetch")
        from contextlib import nullcontext as _nullcontext
        mp_mod.pause_malloc_graph = lambda sync=False: _nullcontext()
        mp_mod.make_prefetch_queue = lambda blocks, device, transformer_options: None
        mp_mod.prefetch_queue_pop = lambda q, device, block, malloc_scope="block": None

        pe_mod = _ensure_mod("comfy.patcher_extension")

        class _WrappersMP:
            OUTER_SAMPLE = ("outer_sample",)
            DIFFUSION_MODEL = ("diffusion_model",)

        pe_mod.WrappersMP = _WrappersMP

        _ensure_pkg("comfy.ldm")
        _ensure_pkg("comfy.ldm.minimax")
        mm_h3 = _ensure_mod("comfy.ldm.minimax.model")
        mm_h3.FRAME_PER_TOKEN = (1, 4, 4, 4, 4)

        def _mask_row_values(mask, latent_t, lat_h, lat_w):
            m = torch.nn.functional.pad(
                mask, (0, lat_w - mask.shape[-1], 0, lat_h - mask.shape[-2]), mode="replicate"
            )
            m = m.reshape(latent_t, lat_h // 2, 2, lat_w // 2, 2).amax(dim=(2, 4))
            values = m.reshape(-1)
            if bool((values >= 1.0 - 1e-3).all()):
                return None
            return values

        mm_h3.mask_row_values = _mask_row_values
        mm_h3.rope_rotation_table = lambda angles, dtype: torch.zeros(
            (1, angles.shape[0], 1, 48, 2, 2), dtype=dtype, device=angles.device
        )
        _ensure_pkg("comfy.ldm.sam3")
        det = _ensure_mod("comfy.ldm.sam3.detector")
        det.box_cxcywh_to_xyxy = lambda x: x
        sam = _ensure_mod("comfy.ldm.sam3.sam")
        sam.rope_2d = lambda *a, **kw: None
        trk = _ensure_mod("comfy.ldm.sam3.tracker")
        trk.fill_holes_in_mask_scores = lambda mask, max_area=0: mask

        def _pack_masks(masks: torch.Tensor) -> torch.Tensor:
            binary = masks > 0
            shifts = torch.arange(8, device=masks.device)
            return (binary.view(*masks.shape[:-1], -1, 8) * (1 << shifts)).sum(-1).byte()

        def _unpack_masks(packed: torch.Tensor) -> torch.Tensor:
            bits = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.uint8, device=packed.device)
            return (packed.unsqueeze(-1) & bits).bool().view(*packed.shape[:-1], -1)

        trk.pack_masks = _pack_masks
        trk.unpack_masks = _unpack_masks

        _ensure_pkg("comfy.text_encoders")
        llama = _ensure_mod("comfy.text_encoders.llama")
        llama.apply_rope = lambda *a, **kw: (None, None)
        mm_te = _ensure_mod("comfy.text_encoders.minimax")
        mm_te.QWEN_IMAGE_MEAN = (0.5, 0.5, 0.5)
        mm_te.QWEN_IMAGE_STD = (0.5, 0.5, 0.5)
        qvl = _ensure_mod("comfy.text_encoders.qwen_vl")
        qvl.smart_resize = lambda h, w, **kw: (h, w)

    # ---- comfy_extras.* ----
    if "comfy_extras.nodes_sam3" not in sys.modules:
        _ensure_pkg("comfy_extras")
        sam3 = _ensure_mod("comfy_extras.nodes_sam3")
        sam3._extract_text_prompts = lambda *a, **kw: []
        sam3._refine_mask = lambda *a, **kw: None

    if "comfy_extras.nodes_minimax_h3" not in sys.modules:
        _ensure_pkg("comfy_extras")
        mh3 = _ensure_mod("comfy_extras.nodes_minimax_h3")
        mh3.CANVAS_MULTIPLE = 32
        mh3.FPS = 24
        mh3.REF_IMAGE_SHORT_EDGE = 768
        mh3._empty_av_latent = lambda *a, **kw: None
        mh3._encode_ref_audio = lambda *a, **kw: None
        mh3._resize = lambda img, w, h: img
        mh3.adapt_canvas = lambda w, h: (w, h)

    # ---- folder_paths / nodes / node_helpers ----
    if "folder_paths" not in sys.modules:
        fp = _ensure_mod("folder_paths")
        fp.get_input_directory = lambda: tempfile.gettempdir()
        fp.get_output_directory = lambda: tempfile.gettempdir()
        fp.get_temp_directory = lambda: tempfile.gettempdir()
        fp.get_user_directory = lambda: tempfile.gettempdir()
        fp.models_dir = os.path.join(tempfile.gettempdir(), "models")
        fp.get_annotated_filepath = lambda name: os.path.join(tempfile.gettempdir(), name)
        fp.exists_annotated_filepath = lambda name: os.path.exists(os.path.join(tempfile.gettempdir(), name))

        def _get_save_image_path(prefix: str, output_dir: str, image_width: int = 0, image_height: int = 0):
            subfolder = os.path.dirname(os.path.normpath(prefix))
            if subfolder == ".":
                subfolder = ""
            filename = os.path.basename(os.path.normpath(prefix))
            full_output_folder = os.path.join(output_dir, subfolder) if subfolder else output_dir
            os.makedirs(full_output_folder, exist_ok=True)
            return full_output_folder, filename, 1, subfolder, prefix

        fp.get_save_image_path = _get_save_image_path

    if "nodes" not in sys.modules:
        nodes_mod = _ensure_mod("nodes")
        nodes_mod.MAX_RESOLUTION = 16384
    if "node_helpers" not in sys.modules:
        nh_mod = _ensure_mod("node_helpers")

        def _conditioning_set_values(conditioning, values=None, append=False):
            values = values or {}
            out = []
            for t in conditioning:
                n = [t[0], t[1].copy()]
                for k, val in values.items():
                    if append and n[1].get(k) is not None:
                        val = n[1][k] + val
                    n[1][k] = val
                out.append(n)
            return out

        nh_mod.conditioning_set_values = _conditioning_set_values


_install_comfy_stubs()


def _ffmpeg_exe() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.isfile(exe):
            return exe
    except Exception:
        pass
    raise RuntimeError("ffmpeg binary required for test fixtures")


@pytest.fixture
def sample_mp4(tmp_path: Path) -> Path:
    """128x96, 30 fps, 1.0 s MP4 with 44100 Hz sine audio."""
    out = tmp_path / "sample.mp4"
    cmd = [
        _ffmpeg_exe(),
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc=size=128x96:rate=30:duration=1.0",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=44100:duration=1.0",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(out),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return out


@pytest.fixture
def rotated_mp4(tmp_path: Path) -> Path:
    """128x64 coded MP4 with 90-deg display rotation (display 64x128), 24 fps, 0.5 s, no audio."""
    out = tmp_path / "rotated.mp4"
    cmd = [
        _ffmpeg_exe(),
        "-y",
        "-noautorotate",
        "-display_rotation:v:0",
        "90",
        "-f",
        "lavfi",
        "-i",
        "color=c=red:s=128x64:r=24:duration=0.5",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(out),
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        fallback = [
            _ffmpeg_exe(),
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:s=128x64:r=24:duration=0.5",
            "-metadata:s:v:0",
            "rotate=90",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(out),
        ]
        subprocess.run(fallback, check=True, capture_output=True)
    return out


@pytest.fixture
def short_audio_mp4(tmp_path: Path) -> Path:
    """128x96, 24 fps, 1.0 s video + 0.4 s audio MP4."""
    out = tmp_path / "short_audio.mp4"
    cmd = [
        _ffmpeg_exe(),
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc=size=128x96:rate=24:duration=1.0",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=44100:duration=0.4",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        str(out),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return out
