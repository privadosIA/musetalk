#!/usr/bin/env python3
"""Exports the models of MuseTalk 1.5 to ONNX (design D2) and writes `models.json` (file, SHA-256, size, source, licence).

Development only; the .NET program never runs Python. Two environments (tools/README.md):
    requirements-torch.txt  for `unet`, `vae`, `whisper`  (PyTorch, diffusers, transformers; run where the weights are)
    requirements-face.txt   for `face`                    (MediaPipe's .tflite models to ONNX with tf2onnx)

    python tools/export_onnx.py --only vae,whisper,unet --weights /weights/models --out models/onnx
    python tools/export_onnx.py --only face --face-task face_landmarker.task --face-full-range-tflite face_detection_full_range.tflite --out models/onnx
    python tools/export_onnx.py --only face-full-range --face-full-range-tflite face_detection_full_range.tflite --out models/onnx

`--weights` has the layout MuseTalk uses (the one Veritmo's study fetches): musetalkV15/{unet.pth,musetalk.json}, sd-vae/, whisper/.
Each torch model is written in fp32 and fp16 (`<name>.fp32.onnx`, `<name>.fp16.onnx`; fp16 keeps float32 inputs and outputs). A model over
1.5 GB (the UNet) is written with its weights in one external file next to it (`<name>.onnx.data`), which models.json lists too.
Every export is checked against the source model on a seeded input and the script fails if the cosine similarity is below the threshold.
Nothing is downloaded and no weights are written outside --out.
"""
import argparse
import hashlib
import json
import os
import sys
import tempfile

# (name in models.json) -> (source description, licence quoted in THIRD_PARTY.md)
SOURCES = {
    "unet": ("TMElyralab/MuseTalk @ b32b9e5e6dcb70f4c9206ca35d094a6e9eec5975, musetalkV15/unet.pth", "MIT code; weights 'for any purpose, even commercially' (owner's decision on the HDTF data, THIRD_PARTY.md)"),
    "vae_encoder": ("stabilityai/sd-vae-ft-mse @ 31f26fdeee1355a5c34592e401dd41e45d25a493", "MIT"),
    "vae_decoder": ("stabilityai/sd-vae-ft-mse @ 31f26fdeee1355a5c34592e401dd41e45d25a493", "MIT"),
    "whisper_tiny_encoder": ("openai/whisper-tiny @ 169d4a4341b33bc18d8881c4b69c2e104e1cc0af", "Apache-2.0"),
    "face_detector": ("MediaPipe face_landmarker.task, face_detector.tflite (BlazeFace short range)", "Apache-2.0 (model card)"),
    "face_landmarker": ("MediaPipe face_landmarker.task, face_landmarks_detector.tflite (Face Landmarker, 478 points)", "Apache-2.0 (model card)"),
    "face_detector_full_range": ("MediaPipe face_detection_full_range.tflite (BlazeFace full range, 192x192), storage.googleapis.com/mediapipe-assets", "Apache-2.0 (model card, Full Range, January 19, 2021)"),
}
EXTERNAL_DATA_ABOVE_PARAMS = 400_000_000  # fp32 weights over ~1.6 GB do not fit one protobuf: external data
COS_FP32, COS_FP16 = 0.9999, 0.995
OPSET = 17


# ---------------------------------------------------------------------------------------------------------------- helpers
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cosine(a, b):
    import numpy as np
    a, b = a.astype("float64").ravel(), b.astype("float64").ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


class Recorder:
    """Collects the entries of models.json (merging with an existing one, so that two environments can add theirs)."""

    def __init__(self, out_dir):
        self.out_dir = out_dir
        self.path = os.path.join(out_dir, "models.json")
        self.entries = {}
        if os.path.exists(self.path):
            with open(self.path, encoding="utf-8") as f:
                self.entries = {e["file"]: e for e in json.load(f)["models"]}

    def add(self, file, name, precision, source_sha256=None):
        full = os.path.join(self.out_dir, file)
        source, licence = SOURCES[name]
        self.entries[file] = {
            "file": file, "model": name, "precision": precision, "sha256": sha256(full), "size": os.path.getsize(full),
            "source": source, "source_file_sha256": source_sha256, "licence": licence,
        }

    def save(self):
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump({"models": [self.entries[k] for k in sorted(self.entries)]}, f, indent=2)
            f.write("\n")


def save_model(model, path, external):
    import onnx
    if external:
        data = os.path.basename(path) + ".data"
        if os.path.exists(path + ".data"):
            os.remove(path + ".data")
        onnx.save(model, path, save_as_external_data=True, all_tensors_to_one_file=True, location=data, size_threshold=1024)
    else:
        onnx.save(model, path)


def torch_to_onnx(module, example_inputs, path, input_names, output_names, dynamic_axes, external):
    """Exports with the TorchScript exporter (explicit, so a newer PyTorch default does not change the result) into a temporary folder and
    re-saves in one file (or one file + one external data file)."""
    import onnx
    import torch
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = os.path.join(tmp, "model.onnx")
        with torch.no_grad():
            torch.onnx.export(module, example_inputs, tmp_path, input_names=input_names, output_names=output_names,
                              dynamic_axes=dynamic_axes, opset_version=OPSET, do_constant_folding=True, dynamo=False)
        model = onnx.load(tmp_path, load_external_data=True)
        save_model(model, path, external)


def to_fp16(fp32_path, fp16_path, external):
    import onnx
    # ONNX Runtime's own converter: onnxconverter-common leaves a mixed-type Cast in the attention blocks that ONNX Runtime refuses to load
    from onnxruntime.transformers.float16 import convert_float_to_float16
    # A model with external weights is over 2 GB in memory: given as a loaded model, the converter's shape inference serialises it whole and protobuf
    # refuses (seen on the real UNet, 3.4 GB). Given as a path, the converter infers the shapes on the file (infer_shapes_path), which has no such limit;
    # skipping the inference instead breaks the types its Resize handling needs (tried: Resize's input ends up in float16 and the model does not load).
    if external:
        model = convert_float_to_float16(fp32_path, keep_io_types=True)
    else:
        model = convert_float_to_float16(onnx.load(fp32_path, load_external_data=True), keep_io_types=True)
    save_model(model, fp16_path, external)


def canonicalize(model):
    """tf2onnx's output is the same graph every time (same operations, attributes and values) but not the same bytes: the numeric suffixes of
    internal names, the order of the initializers and the `unk__N` names of dynamic dimensions change from run to run. Renames every node and
    internal tensor by order of appearance, sorts the initializers by that name and names the dynamic batch dimension `batch`, so that
    exporting twice gives the same file (task 0.3). Graph inputs and outputs keep their names."""
    import hashlib
    from onnx import numpy_helper
    g = model.graph
    keep = {i.name for i in g.input} | {o.name for o in g.output}
    mapping = {}

    def rename(name):
        if not name or name in keep:
            return name
        if name not in mapping:
            mapping[name] = f"t{len(mapping)}"
        return mapping[name]

    for index, node in enumerate(g.node):
        for k, x in enumerate(node.input):
            node.input[k] = rename(x)
        for k, x in enumerate(node.output):
            node.output[k] = rename(x)
        node.name = f"n{index}"
    unused = sorted((i for i in g.initializer if i.name not in mapping and i.name not in keep),
                    key=lambda i: hashlib.sha256(numpy_helper.to_array(i).tobytes()).hexdigest())
    for i in g.initializer:
        if i.name in mapping or i.name in keep:
            i.name = rename(i.name)
    for i in unused:
        i.name = rename(i.name)
    ordered = sorted(g.initializer, key=lambda i: i.name)
    del g.initializer[:]
    g.initializer.extend(ordered)
    del g.value_info[:]  # shape hints carry the old names; ONNX Runtime infers them again
    for value in list(g.input) + list(g.output):
        for dim in value.type.tensor_type.shape.dim:
            if dim.dim_param.startswith("unk__"):
                dim.dim_param = "batch"
    return model


def check(onnx_path, reference_outputs, feeds, threshold, label):
    """Runs the ONNX file (ONNX Runtime, CPU) on `feeds` and compares with the source model's outputs."""
    import onnxruntime as ort
    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    outputs = session.run(None, feeds)
    worst = 1.0
    for i, (got, want) in enumerate(zip(outputs, reference_outputs)):
        c = cosine(got, want)
        worst = min(worst, c)
        print(f"  {label} output {i}: cos {c:.6f}  max abs diff {abs(got - want).max():.3g}")
    if worst < threshold:
        sys.exit(f"{label}: cosine {worst:.6f} is below {threshold}: the export does not match the source model")


def export_pair(name, module, example_inputs, input_names, output_names, dynamic_axes, out_dir, rec, n_params, source_sha, feeds):
    """fp32 then fp16 of one torch model, each checked against the torch outputs."""
    import torch
    external = n_params > EXTERNAL_DATA_ABOVE_PARAMS
    with torch.no_grad():
        result = module(*example_inputs)
    reference = [o.detach().cpu().numpy() for o in (result if isinstance(result, tuple) else (result,))]
    for precision, threshold in (("fp32", COS_FP32), ("fp16", COS_FP16)):
        file = f"{name}.{precision}.onnx"
        path = os.path.join(out_dir, file)
        print(f"{file} ...")
        if precision == "fp32":
            torch_to_onnx(module, example_inputs, path, input_names, output_names, dynamic_axes, external)
        else:
            to_fp16(os.path.join(out_dir, f"{name}.fp32.onnx"), path, external)
        check(path, reference, feeds, threshold, file)
        rec.add(file, name, precision, source_sha)
        if external:
            rec.add(file + ".data", name, precision + " (external weights of " + file + ")", source_sha)
    rec.save()


# --------------------------------------------------------------------------------------------------------------- the models
def positional_encoding(d_model=384, max_len=5000):
    """Copied from musetalk/models/unet.py (MIT, the pinned commit): the constant that MuseTalk adds to the audio features before the UNet."""
    import math
    import torch
    import torch.nn as nn

    class PositionalEncoding(nn.Module):
        def __init__(self):
            super().__init__()
            pe = torch.zeros(max_len, d_model)
            position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
            div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
            pe[:, 0::2] = torch.sin(position * div_term)
            pe[:, 1::2] = torch.cos(position * div_term)
            self.register_buffer("pe", pe.unsqueeze(0))

        def forward(self, x):
            return x + self.pe[:, : x.size(1), :]

    return PositionalEncoding()


def make_wrappers():
    import torch
    import torch.nn as nn

    class UNetWithPositionalEncoding(nn.Module):
        """(latents (B,8,32,32), audio window (B,50,384)) -> predicted latents (B,4,32,32), timestep 0 (single step) and the audio encoding inside."""

        def __init__(self, unet, pe):
            super().__init__()
            self.unet, self.pe = unet, pe

        def forward(self, latents, audio):
            timestep = torch.zeros(1, dtype=torch.long)
            return self.unet(latents, timestep, encoder_hidden_states=self.pe(audio)).sample

    class VaeEncoder(nn.Module):
        """image (B,3,256,256) in [-1,1] -> (mean, std) of the latent distribution, both times the scaling factor. The original draws `sample()`;
        the port uses the mean (design D1.4)."""

        def __init__(self, vae):
            super().__init__()
            self.vae, self.scale = vae, float(vae.config.scaling_factor)

        def forward(self, image):
            dist = self.vae.encode(image).latent_dist
            return dist.mean * self.scale, dist.std * self.scale

    class VaeDecoder(nn.Module):
        """scaled latents (B,4,32,32) -> image (B,3,256,256) in about [-1,1] (the caller maps to 0..255 and BGR as MuseTalk does)."""

        def __init__(self, vae):
            super().__init__()
            self.vae, self.scale = vae, float(vae.config.scaling_factor)

        def forward(self, latents):
            return self.vae.decode(latents / self.scale).sample

    class WhisperEncoder(nn.Module):
        """log-mel (B,80,3000) -> the five hidden states stacked: (B,1500,5,384), as MuseTalk's `torch.stack(hidden_states, dim=2)`."""

        def __init__(self, encoder):
            super().__init__()
            self.encoder = encoder

        def forward(self, input_features):
            return torch.stack(self.encoder(input_features, output_hidden_states=True).hidden_states, dim=2)

    return UNetWithPositionalEncoding, VaeEncoder, VaeDecoder, WhisperEncoder


def n_params(module):
    return sum(p.numel() for p in module.parameters())


def export_unet(unet_model, out_dir, rec, source_sha=None, seed=0):
    import torch
    UNetPE, *_ = make_wrappers()
    module = UNetPE(unet_model.eval().float(), positional_encoding().eval()).eval()
    g = torch.Generator().manual_seed(seed)
    latents, audio = torch.randn(2, 8, 32, 32, generator=g), torch.randn(2, 50, 384, generator=g)
    export_pair("unet", module, (latents, audio), ["latents", "audio"], ["pred_latents"],
                {"latents": {0: "batch"}, "audio": {0: "batch"}, "pred_latents": {0: "batch"}}, out_dir, rec, n_params(module), source_sha,
                {"latents": latents.numpy(), "audio": audio.numpy()})


def export_vae(vae, out_dir, rec, source_sha=None, seed=0):
    import torch
    _, VaeEncoder, VaeDecoder, _ = make_wrappers()
    vae = vae.eval().float()
    g = torch.Generator().manual_seed(seed)
    image, latents = torch.rand(2, 3, 256, 256, generator=g) * 2 - 1, torch.randn(2, 4, 32, 32, generator=g)
    export_pair("vae_encoder", VaeEncoder(vae).eval(), (image,), ["image"], ["latent_mean", "latent_std"],
                {"image": {0: "batch"}, "latent_mean": {0: "batch"}, "latent_std": {0: "batch"}}, out_dir, rec, n_params(vae), source_sha, {"image": image.numpy()})
    export_pair("vae_decoder", VaeDecoder(vae).eval(), (latents,), ["latents"], ["image"],
                {"latents": {0: "batch"}, "image": {0: "batch"}}, out_dir, rec, n_params(vae), source_sha, {"latents": latents.numpy()})


def export_whisper(encoder, out_dir, rec, source_sha=None, seed=0):
    import torch
    *_, WhisperEncoder = make_wrappers()
    g = torch.Generator().manual_seed(seed)
    features = torch.randn(1, 80, 3000, generator=g)
    export_pair("whisper_tiny_encoder", WhisperEncoder(encoder.eval().float()).eval(), (features,), ["input_features"], ["hidden_states"],
                {"input_features": {0: "batch"}, "hidden_states": {0: "batch"}}, out_dir, rec, n_params(encoder), source_sha, {"input_features": features.numpy()})


def _convert_face_model(tflite, name, size, lo, hi, source_sha, out_dir, rec, seed):
    """One MediaPipe .tflite to ONNX with tf2onnx, canonicalised, and checked against the .tflite's own outputs (LiteRT) on a seeded input."""
    import numpy as np
    import onnx
    import onnxruntime as ort
    import tf2onnx
    from ai_edge_litert.interpreter import Interpreter

    file = f"{name}.onnx"
    path = os.path.join(out_dir, file)
    print(f"{file} ...")
    tf2onnx.convert.from_tflite(tflite, opset=OPSET, output_path=path)
    onnx.save(canonicalize(onnx.load(path)), path)
    x = np.random.default_rng(seed).uniform(lo, hi, size=(1, size, size, 3)).astype(np.float32)
    interp = Interpreter(model_path=tflite)
    interp.allocate_tensors()
    inp, outs = interp.get_input_details()[0], interp.get_output_details()
    interp.set_tensor(inp["index"], x)
    interp.invoke()
    reference = [interp.get_tensor(o["index"]) for o in outs]
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    got = session.run(None, {session.get_inputs()[0].name: x})
    for i, want in enumerate(reference):  # outputs can come in another order: match by shape and name
        match = [g for g, o in zip(got, session.get_outputs()) if g.shape == want.shape and o.name == outs[i]["name"]] or [g for g in got if g.shape == want.shape]
        c = cosine(match[0], want)
        print(f"  {file} output {outs[i]['name']} {tuple(want.shape)}: cos {c:.6f}  max abs diff {abs(match[0] - want).max():.3g}")
        if c < COS_FP32:
            sys.exit(f"{file}: cosine {c:.6f} is below {COS_FP32}: the conversion does not match the .tflite")
    rec.add(file, name, "fp32", source_sha)


def export_face(task_path, out_dir, rec, seed=0):
    """BlazeFace (short range) and the Face Landmarker out of MediaPipe's .task bundle (a zip of .tflite files), with tf2onnx; checked against the .tflite
    outputs with LiteRT on a seeded input. NHWC float32 inputs, as the .tflite files have them."""
    import zipfile

    task_sha = sha256(task_path)
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(task_path) as z:
        for member, name, size, lo, hi in (("face_detector.tflite", "face_detector", 128, -1.0, 1.0),
                                           ("face_landmarks_detector.tflite", "face_landmarker", 256, 0.0, 1.0)):
            _convert_face_model(z.extract(member, tmp), name, size, lo, hi, task_sha, out_dir, rec, seed)
    rec.save()


def export_face_full_range(tflite_path, out_dir, rec, seed=0):
    """BlazeFace full range (a stand-alone .tflite: it is not inside the Face Landmarker bundle): 192x192 input in [-1, 1], 2304 anchors."""
    _convert_face_model(tflite_path, "face_detector_full_range", 192, -1.0, 1.0, sha256(tflite_path), out_dir, rec, seed)
    rec.save()


# ------------------------------------------------------------------------------------------------------------------- main
def main(argv=None):
    # a fixed hash seed keeps the order of Python sets and dicts, and so the exported bytes, the same from run to run
    if os.environ.get("PYTHONHASHSEED") != "0" and not os.environ.get("MUSETALK_TOOLS_REEXEC"):
        os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, "PYTHONHASHSEED": "0", "MUSETALK_TOOLS_REEXEC": "1"})
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="vae,whisper,unet,face", help="comma-separated: unet, vae, whisper, face (short-range detector and landmarker, and the full-range detector too when --face-full-range-tflite is given), face-full-range (only that one)")
    ap.add_argument("--weights", help="MuseTalk's models folder (musetalkV15/, sd-vae/, whisper/)")
    ap.add_argument("--face-task", help="MediaPipe's face_landmarker.task")
    ap.add_argument("--face-full-range-tflite", help="MediaPipe's face_detection_full_range.tflite (BlazeFace full range)")
    ap.add_argument("--out", required=True, help="where the .onnx files and models.json go (never inside the repository)")
    args = ap.parse_args(argv)

    repo = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    out = os.path.realpath(args.out)
    if out == repo or out.startswith(repo + os.sep):
        sys.exit("--out is inside the repository: the .onnx files and weights are never kept in it")
    os.makedirs(out, exist_ok=True)
    wanted = {s.strip() for s in args.only.split(",") if s.strip()}
    unknown = wanted - {"unet", "vae", "whisper", "face", "face-full-range"}
    if unknown:
        sys.exit(f"unknown model(s): {', '.join(sorted(unknown))}")
    if wanted & {"unet", "vae", "whisper"} and not args.weights:
        sys.exit("--weights is needed for unet, vae and whisper")
    if "face" in wanted and not args.face_task:
        sys.exit("--face-task is needed for face")
    if "face-full-range" in wanted and not args.face_full_range_tflite:
        sys.exit("--face-full-range-tflite is needed for face-full-range")

    rec = Recorder(out)
    if "vae" in wanted:
        from diffusers import AutoencoderKL
        folder = os.path.join(args.weights, "sd-vae")
        export_vae(AutoencoderKL.from_pretrained(folder), out, rec, sha256(os.path.join(folder, "diffusion_pytorch_model.bin")))
    if "whisper" in wanted:
        from transformers import WhisperModel
        folder = os.path.join(args.weights, "whisper")
        export_whisper(WhisperModel.from_pretrained(folder).encoder, out, rec, sha256(os.path.join(folder, "pytorch_model.bin")))
    if "unet" in wanted:
        import torch
        from diffusers import UNet2DConditionModel
        folder = os.path.join(args.weights, "musetalkV15")
        with open(os.path.join(folder, "musetalk.json"), encoding="utf-8") as f:
            unet = UNet2DConditionModel(**json.load(f))
        unet.load_state_dict(torch.load(os.path.join(folder, "unet.pth"), map_location="cpu"))
        export_unet(unet, out, rec, sha256(os.path.join(folder, "unet.pth")))
    if "face" in wanted:
        export_face(args.face_task, out, rec)
    if "face-full-range" in wanted or ("face" in wanted and args.face_full_range_tflite):
        export_face_full_range(args.face_full_range_tflite, out, rec)
    print(f"models.json: {rec.path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
