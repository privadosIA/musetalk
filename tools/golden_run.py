#!/usr/bin/env python3
"""Golden run: runs the ORIGINAL MuseTalk 1.5 pipeline (scripts/inference.py of the pinned commit, step by step) on the fixture clip and
records, stage by stage, what the C# port is compared with (design D0, task 0.3). Run it ONCE, on the owner's server, inside the container
of Veritmo's lip-sync study (scripts/study-lipsync/musetalk/Dockerfile there), never on the development Mac:

    docker run --rm --user $(id -u):$(id -g) -e HOME=/tmp -e CUDA_VISIBLE_DEVICES= \\
        -v $LIPSYNC_WEIGHTS/musetalk:/weights -v $PWD:/work --entrypoint python veritmo-study/lipsync-musetalk:1 \\
        /work/tools/golden_run.py --clip /work/tests/fixtures/clip.mp4 --audio /work/tests/fixtures/voice.wav \\
        --out /work/tests/fixtures/cpu-fp32 --device cpu
    docker run --rm --gpus all ... (same, without CUDA_VISIBLE_DEVICES) ... --out /work/tests/fixtures/cuda-fp16 --device cuda --fp16 --minimal

It does not change the original: every step is the code of inference.py, calling the original's own functions, and it checks its own
re-statements (the box rule, the latents, the blend mask) against the original's results, bit for bit where they are deterministic.
What it writes into --out (all small; the run fails over --max-mb):
    landmarks68.npy (N,68,2 int32)       the original's DWPose face points per frame, as it uses them
    boxes_original.npy (N,4)             what get_landmark_and_bbox returned; boxes_rule.npy the same rule re-stated here; box_rule_matches.npy
    crops/%08d.png                       the 256x256 crops (v15: y2 + extra_margin, Lanczos, aspect ratio not kept)
    latents_*.npy                        masked/ref mean and std (scaled), and the original's sampled 8-channel input (seeded)
    audio16k.npy (the original's resampled signal), mel.npy, whisper_hidden.npy, whisper_chunks.npy (T,50,384), whisper_chunks_fps30.npz   audio stages (skipped with --minimal)
    pred_latents.npy, decoded/%08d.png   UNet output and its VAE decode
    masks/, final_lower/, blend_boxes.npy   the blend mask (blurred, in the 1.5x square box) and the lower half of the final frames
    manifest.json                        versions, commit, SHA-256 of the weights and inputs, and of every file written
"""
import argparse
import copy
import glob
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip", required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", choices=["cpu", "cuda"], required=True)
    ap.add_argument("--fp16", action="store_true", help="half precision, as inference.py --use_float16")
    ap.add_argument("--minimal", action="store_true", help="only landmarks, boxes, crops, latents, UNet output and its decode (the fp16 run)")
    ap.add_argument("--seed", type=int, default=0, help="seeds torch before the latents are drawn (the original draws them at random)")
    ap.add_argument("--bbox-shift", type=int, default=0)
    ap.add_argument("--extra-margin", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--extra-fps", type=int, default=30, help="also record the whisper windows for this fps (the study ran its clip at 30)")
    ap.add_argument("--musetalk", default="/opt/MuseTalk", help="the MuseTalk checkout of the container")
    ap.add_argument("--weights", default="/weights", help="folder with models/ (the layout the study's fetch.py makes)")
    ap.add_argument("--max-mb", type=float, default=16.0)
    ap.add_argument("--frame-step", type=int, default=5,
                    help="keep every Nth frame of the per-frame fixtures (images, latents, UNet output, whisper windows), always the first and the last "
                         "(the audio window's padding); the run itself still goes over every frame. 1 keeps all of them")
    return ap.parse_args(argv)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pinned_commit(musetalk_dir):
    """The checkout in the container is not a git repository: fall back to the commit this repository pins in third_party/REVISION."""
    got = subprocess.run(["git", "-C", musetalk_dir, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if got:
        return got
    revision = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "third_party", "REVISION")
    with open(revision, encoding="utf-8") as f:
        return f.readline().split()[-1]


def main():
    args = parse_args()
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""  # before torch is imported: the original then runs everything (DWPose, S3FD, BiSeNet) on the CPU
    os.makedirs(args.out, exist_ok=True)
    os.chdir(args.musetalk)
    sys.path.insert(0, args.musetalk)
    if not os.path.exists("models"):
        os.symlink(os.path.join(args.weights, "models"), "models")

    import cv2
    import numpy as np
    import torch
    from PIL import Image
    from transformers import WhisperModel

    from musetalk.utils import preprocessing as P
    from musetalk.utils.audio_processor import AudioProcessor
    from musetalk.utils.blending import face_seg, get_crop_box, get_image
    from musetalk.utils.face_parsing import FaceParsing
    from musetalk.utils.utils import datagen, get_file_type, get_video_fps, load_all_model
    from mmpose.apis import inference_topdown
    from mmpose.structures import merge_data_samples

    if get_file_type(args.clip) != "video":
        sys.exit(f"{args.clip} is not a video")
    out = os.path.realpath(args.out)
    for sub in ("crops", "decoded") + (() if args.minimal else ("masks", "final_lower")):
        os.makedirs(os.path.join(out, sub), exist_ok=True)

    device = torch.device("cuda:0" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    if args.device == "cuda" and device.type != "cuda":
        sys.exit("--device cuda but CUDA is not available")

    # ---- models, as inference.py (lines 44-68 and 71-77 of the pinned commit)
    vae, unet, pe = load_all_model(unet_model_path="models/musetalkV15/unet.pth", vae_type="sd-vae",
                                   unet_config="models/musetalkV15/musetalk.json", device=device)
    timesteps = torch.tensor([0], device=device)
    if args.fp16:
        pe = pe.half()
        vae.vae = vae.vae.half()
        unet.model = unet.model.half()
    pe = pe.to(device)
    vae.vae = vae.vae.to(device)
    unet.model = unet.model.to(device)
    audio_processor = AudioProcessor(feature_extractor_path="models/whisper")
    weight_dtype = unet.model.dtype
    whisper = WhisperModel.from_pretrained("models/whisper").to(device=device, dtype=weight_dtype).eval()
    whisper.requires_grad_(False)
    fp = FaceParsing(left_cheek_width=90, right_cheek_width=90)  # v15 defaults of inference.py

    with torch.no_grad():
        # ---- frames, as inference.py: ffmpeg -i clip %08d.png at the clip's own fps
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["ffmpeg", "-v", "fatal", "-i", args.clip, "-start_number", "0", os.path.join(tmp, "%08d.png")], check=True)
            img_list = sorted(glob.glob(os.path.join(tmp, "*.png")))
            fps = get_video_fps(args.clip)

            # ---- audio
            feats, librosa_length = audio_processor.get_audio_feature(args.audio)
            chunks = audio_processor.get_whisper_chunk(feats, device, weight_dtype, whisper, librosa_length, fps=fps,
                                                       audio_padding_length_left=2, audio_padding_length_right=2)
            n_frames = chunks.shape[0]
            keep = sorted(set(range(0, n_frames, max(1, args.frame_step))) | {n_frames - 1})
            np.save(os.path.join(out, "frame_indices.npy"), np.array(keep, dtype=np.int32))  # row j of every per-frame .npy is frame keep[j]; PNG names carry the frame number
            if not args.minimal:
                import librosa
                np.save(os.path.join(out, "audio16k.npy"), librosa.load(args.audio, sr=16000)[0].astype(np.float32))  # what the original feeds to the mel
                np.save(os.path.join(out, "mel.npy"), feats[0][0, :, :256].float().cpu().numpy())
                hidden = torch.stack(whisper.encoder(feats[0].to(device).to(weight_dtype), output_hidden_states=True).hidden_states, dim=2)
                np.save(os.path.join(out, "whisper_hidden.npy"), hidden[:, :110].float().cpu().numpy())
                np.save(os.path.join(out, "whisper_chunks.npy"), chunks[keep].float().cpu().numpy())  # (len(keep),50,384): the windows of the kept frames
                if args.extra_fps and args.extra_fps != int(fps):
                    chunks_x = audio_processor.get_whisper_chunk(feats, device, weight_dtype, whisper, librosa_length, fps=args.extra_fps,
                                                                 audio_padding_length_left=2, audio_padding_length_right=2)
                    frames_x = list(range(0, chunks_x.shape[0], 6))  # a subset: the whole set would be too big for the repository
                    np.savez(os.path.join(out, f"whisper_chunks_fps{args.extra_fps}.npz"), frame_indices=np.array(frames_x),
                             audio_index=np.array([math.floor(i * 50 / args.extra_fps) for i in frames_x]), chunks=chunks_x[frames_x].float().cpu().numpy())

            # ---- landmarks and boxes (original: DWPose + S3FD), then the box rule re-stated, to prove we understand it
            coord_list, frame_list = P.get_landmark_and_bbox(img_list, args.bbox_shift)
            if any(tuple(map(float, c)) == tuple(P.coord_placeholder) for c in coord_list):
                sys.exit("a frame has no face for the original (placeholder box): choose another clip")
            landmarks = []
            for frame in frame_list:
                keypoints = merge_data_samples(inference_topdown(P.model, frame)).pred_instances.keypoints
                landmarks.append(keypoints[0][23:91].astype(np.int32))
            landmarks = np.stack(landmarks)
            boxes_rule, matches = [], []
            for lm, original in zip(landmarks, coord_list):
                y29 = int(lm[29][1]) + args.bbox_shift
                y_max = int(lm[:, 1].max())
                y1 = max(0, y29 - (y_max - y29))
                box = (int(lm[:, 0].min()), y1, int(lm[:, 0].max()), y_max)
                boxes_rule.append(box)
                matches.append(tuple(int(v) for v in original) == box)
            np.save(os.path.join(out, "landmarks68.npy"), landmarks)
            np.save(os.path.join(out, "boxes_original.npy"), np.array(coord_list, dtype=np.int32))
            np.save(os.path.join(out, "boxes_rule.npy"), np.array(boxes_rule, dtype=np.int32))
            np.save(os.path.join(out, "box_rule_matches.npy"), np.array(matches))
            print(f"box rule re-stated: {sum(matches)}/{len(matches)} frames equal the original's (the others used S3FD's fallback box)")

            # ---- crops and latents, seeded
            def crop_of(frame, bbox):
                x1, y1, x2, y2 = (int(v) for v in bbox)
                y2 = min(y2 + args.extra_margin, frame.shape[0])
                return cv2.resize(frame[y1:y2, x1:x2], (256, 256), interpolation=cv2.INTER_LANCZOS4)

            def latents_of(crop):
                """vae.get_latents_for_unet, re-stated to also keep the distribution's mean and std (the original keeps only a random sample)."""
                parts = {}
                for name, half in (("masked", True), ("ref", False)):
                    x = vae.preprocess_img(crop, half_mask=half)
                    dist = vae.vae.encode(x.to(vae.vae.dtype)).latent_dist
                    parts[name] = (vae.scaling_factor * dist.mean, vae.scaling_factor * dist.std, vae.scaling_factor * dist.sample())
                return parts, torch.cat([parts["masked"][2], parts["ref"][2]], dim=1)

            crops = [crop_of(f, b) for f, b in zip(frame_list, coord_list)]
            torch.manual_seed(args.seed)
            expected = vae.get_latents_for_unet(crops[0])
            torch.manual_seed(args.seed)
            mine = latents_of(crops[0])[1]
            if not torch.equal(expected, mine):
                sys.exit("the re-stated latents differ from vae.get_latents_for_unet: stop, the golden run does not reproduce the original")
            torch.manual_seed(args.seed)
            all_parts, input_latents = [], []
            for crop in crops:
                parts, latent = latents_of(crop)
                all_parts.append(parts)
                input_latents.append(latent)
            if len(crops) != n_frames:
                sys.exit(f"{len(crops)} frames but {n_frames} audio windows: the clip and the audio must have the same length")
            for i in keep:
                cv2.imwrite(os.path.join(out, "crops", f"{i:08d}.png"), crops[i])
            for name in ("masked", "ref"):
                np.save(os.path.join(out, f"latents_{name}_mean.npy"), torch.cat([all_parts[i][name][0] for i in keep]).float().cpu().numpy())
                np.save(os.path.join(out, f"latents_{name}_std.npy"), torch.cat([all_parts[i][name][1] for i in keep]).float().cpu().numpy())
            np.save(os.path.join(out, "latents_input_sampled.npy"), torch.cat([input_latents[i] for i in keep]).float().cpu().numpy())

            # ---- UNet and decode, as inference.py (cycle, datagen, batches)
            frame_cycle, coord_cycle, latent_cycle = frame_list + frame_list[::-1], coord_list + coord_list[::-1], input_latents + input_latents[::-1]
            preds, recon_frames = [], []
            for whisper_batch, latent_batch in datagen(whisper_chunks=chunks, vae_encode_latents=latent_cycle, batch_size=args.batch_size,
                                                       delay_frame=0, device=device):
                audio_feature_batch = pe(whisper_batch)
                pred = unet.model(latent_batch.to(dtype=unet.model.dtype), timesteps, encoder_hidden_states=audio_feature_batch).sample
                preds.append(pred.float().cpu())
                recon_frames.extend(vae.decode_latents(pred))
            pred_all = torch.cat(preds)
            np.save(os.path.join(out, "pred_latents.npy"), pred_all[keep].numpy())
            for i in keep:
                cv2.imwrite(os.path.join(out, "decoded", f"{i:08d}.png"), recon_frames[i])

            # ---- blend back, as inference.py, plus the mask the original used (re-stating get_image and checking it equals the original)
            if not args.minimal:
                blend_boxes = []
                for i, res_frame in enumerate(recon_frames):
                    bbox = coord_cycle[i % len(coord_cycle)]
                    ori = copy.deepcopy(frame_cycle[i % len(frame_cycle)])
                    x1, y1, x2, y2 = (int(v) for v in bbox)
                    y2 = min(y2 + args.extra_margin, frame_list[-1].shape[0])
                    res = cv2.resize(res_frame.astype(np.uint8), (x2 - x1, y2 - y1))
                    combined = get_image(ori, res, [x1, y1, x2, y2], mode="jaw", fp=fp)

                    # get_image of blending.py, line by line, keeping the mask
                    body = Image.fromarray(ori[:, :, ::-1])
                    face = Image.fromarray(res[:, :, ::-1])
                    crop_box, _ = get_crop_box([x1, y1, x2, y2], 1.5)
                    x_s, y_s, x_e, y_e = crop_box
                    face_large = body.crop(crop_box)
                    ori_shape = face_large.size
                    mask_small = face_seg(face_large, mode="jaw", fp=fp).crop((x1 - x_s, y1 - y_s, x2 - x_s, y2 - y_s))
                    mask_image = Image.new("L", ori_shape, 0)
                    mask_image.paste(mask_small, (x1 - x_s, y1 - y_s, x2 - x_s, y2 - y_s))
                    width, height = mask_image.size
                    top = int(height * 0.5)
                    lower = Image.new("L", ori_shape, 0)
                    lower.paste(mask_image.crop((0, top, width, height)), (0, top))
                    kernel = int(0.05 * ori_shape[0] // 2 * 2) + 1
                    mask_array = cv2.GaussianBlur(np.array(lower), (kernel, kernel), 0)
                    face_large.paste(face, (x1 - x_s, y1 - y_s, x2 - x_s, y2 - y_s))
                    body.paste(face_large, crop_box[:2], Image.fromarray(mask_array))
                    mine_combined = np.array(body)[:, :, ::-1]
                    if not np.array_equal(mine_combined, combined):
                        sys.exit(f"frame {i}: the re-stated get_image differs from the original's: stop, the mask would not be the one used")

                    h_frame, w_frame = combined.shape[:2]
                    ya, yb, xa, xb = max(0, y_s + top), min(h_frame, y_e), max(0, x_s), min(w_frame, x_e)
                    if i in keep:
                        cv2.imwrite(os.path.join(out, "masks", f"{i:08d}.png"), mask_array)
                        cv2.imwrite(os.path.join(out, "final_lower", f"{i:08d}.png"), combined[ya:yb, xa:xb])
                    blend_boxes.append([x_s, y_s, x_e, y_e, x1, y1, x2, y2, xa, ya, xb, yb])
                np.save(os.path.join(out, "blend_boxes.npy"), np.array(blend_boxes, dtype=np.int32))

    # ---- manifest
    import cv2 as _cv2
    import diffusers, mmpose, transformers
    files = {}
    total = 0
    for root, _, names in os.walk(out):
        for n in sorted(names):
            if n == "manifest.json":
                continue
            p = os.path.join(root, n)
            files[os.path.relpath(p, out)] = {"sha256": sha256(p), "size": os.path.getsize(p)}
            total += os.path.getsize(p)
    manifest = {
        "args": vars(args), "fps": fps, "frames": len(frame_list), "device": str(device),
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "diffusers": diffusers.__version__, "transformers": transformers.__version__,
                     "mmpose": mmpose.__version__, "numpy": np.__version__, "opencv": _cv2.__version__},
        "musetalk_commit": pinned_commit(args.musetalk),
        "inputs": {os.path.basename(p): sha256(p) for p in (args.clip, args.audio)},
        "weights_sha256": {w: sha256(os.path.join(args.weights, "models", w)) for w in (
            "musetalkV15/unet.pth", "musetalkV15/musetalk.json", "sd-vae/diffusion_pytorch_model.bin", "whisper/pytorch_model.bin",
            "dwpose/dw-ll_ucoco_384.pth", "face-parse-bisent/79999_iter.pth")},
        "total_bytes": total, "files": files,
    }
    with open(os.path.join(out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    print(f"{len(files)} files, {total / 1e6:.1f} MB in {out}")
    if total > args.max_mb * 1e6:
        sys.exit(f"{total / 1e6:.1f} MB is over --max-mb {args.max_mb}: the fixture must stay small (tests/fixtures is committed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
