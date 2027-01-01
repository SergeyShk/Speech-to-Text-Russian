# Models

## Default model

Speech is recognized by [GigaAM-v4](https://github.com/salute-developers/GigaAM) E2E RNN-T (`gigaam-v4-e2e-rnnt`) - an open speech recognition model for Russian and English by SberDevices under the MIT license. Russian and English can appear in one recording. It writes text with punctuation, capital letters and numbers as digits right away. The model runs through [onnx-asr](https://github.com/istupakov/onnx-asr) and ONNX Runtime, without PyTorch, with int8 weights on a CPU by default.

## Other models

Any onnx-asr model can be chosen by name with `-m` or the `model` argument of `Transcriber`; it is downloaded from Hugging Face on the first run. Models that recognize Russian:

| Model | Features |
| :---- | :------- |
| `gigaam-v4-e2e-rnnt`, `gigaam-v4-e2e-ctc` | Russian and English; punctuation, capital letters and numbers as digits; CTC is usually faster than RNN-T |
| `gigaam-v4-rnnt`, `gigaam-v4-ctc` | Russian and English; lowercase without punctuation, numbers as words |
| `gigaam-v3-e2e-rnnt`, `gigaam-v3-e2e-ctc` | Russian only; punctuation, capital letters and numbers as digits |
| `gigaam-v3-rnnt`, `gigaam-v3-ctc`, `gigaam-v2-rnnt`, `gigaam-v2-ctc` | Russian only; lowercase without punctuation, numbers as words |
| `t-tech/t-one` | T-Bank model for telephone speech |
| `nemo-fastconformer-ru-rnnt`, `nemo-fastconformer-ru-ctc` | NVIDIA NeMo FastConformer for Russian with punctuation |
| `alphacep/vosk-model-ru`, `alphacep/vosk-model-small-ru` | Vosk models; small is for low-end computers |
| `onnx-community/whisper-large-v3-turbo` | OpenAI Whisper multilingual model; much heavier than the others |
| `nemo-parakeet-tdt-0.6b-v3` | NVIDIA multilingual model |

The full list and the model file formats are in the [onnx-asr documentation](https://github.com/istupakov/onnx-asr). Which model is best for your recordings is shown by a [quality evaluation](evaluation.md) on your own references:

``` bash
stt-ru evaluate eval.csv -m gigaam-v4-e2e-rnnt -m t-tech/t-one -m alphacep/vosk-model-ru
```

## Parameters { #options }

The model, device and speech detection parameters are shared by the `transcribe`, `evaluate` and `serve` commands.

| Parameter | Default | Description |
| :-------- | :------ | :---------- |
| `-m`, `--model` | `gigaam-v4-e2e-rnnt` | onnx-asr model; can be repeated for `evaluate` |
| `--quantization` | `auto` | Weight quantization: `auto` - by device (see [below](#quantization)), `int8`, `fp16` or `none` - original weights |
| `--model-dir` | - | Folder with model files; for `evaluate` only with one model |
| `--device` | `auto` | Device: `auto`, `cpu`, `cuda`, `coreml`, `directml` (see [Installation](installation.md#devices)) |
| `--mono` | off | Mix channels into one |
| `--ffmpeg` | - | Path to the ffmpeg program |
| `--vad-threshold`, `--min-speech-ms`, `--max-speech-s`, `--min-silence-ms`, `--speech-pad-ms` | see [below](#vad) | Speech detection parameters |

## Quantization { #quantization }

By default (`auto`) the weights depend on the device. On a CPU, CoreML and DirectML these are int8: about four times smaller than the original ones and usually faster on a CPU. On an NVIDIA GPU int8 weights are several times slower, so `gigaam-v4-*` models are loaded in fp16 and the others with the original weights. fp16 weights are half the size of the original ones, and not every model has them.

`--quantization none` takes the original weights; a [quality evaluation](evaluation.md) with both values shows the difference on your recordings. If the model or the `--model-dir` folder has no int8 weights, the original ones are loaded with a warning.

## Model files on disk { #local }

`--model-dir` (the `model_dir` argument) takes the recognition model files from a folder: for example, a model downloaded by hand. If the folder does not exist, the model is downloaded into it. If the folder holds weights other than the ones `--quantization auto` chooses for the device, set the quantization explicitly; the original weights are loaded instead of int8 even without it. Silero VAD is still taken from the Hugging Face cache, so on a computer without internet it is simpler to copy the whole cache and point `HF_HOME` to it (see [Installation](installation.md#models)).

``` bash
stt-ru transcribe call.wav -m gigaam-v4-e2e-rnnt --model-dir /models/gigaam-v4-e2e-rnnt
```

The GigaAM v4, Silero VAD and speaker separation models are pinned to a revision of their files on Hugging Face: updates there do not change the results of an installed stt-ru version. Other models are downloaded at their latest revision.

## Speaker separation { #diarization }

[Speaker separation](transcribe.md#diarization) uses two more models. On first use they are downloaded to the Hugging Face cache (about 35 MB together); `--model-dir` does not apply to them.

| Model | What it does | License |
| :---- | :----------- | :------ |
| [pyannote segmentation 3.0](https://huggingface.co/onnx-community/pyannote-segmentation-3.0) | Finds who is speaking in 10 s windows | MIT |
| [CAM++ from WeSpeaker](https://huggingface.co/Wespeaker/wespeaker-voxceleb-campplus-LM) | Computes a voiceprint to join the turns of one person | Apache-2.0 on the model card, CC BY 4.0 according to the authors (see below) |

The CAM++ model card says Apache-2.0, while the [WeSpeaker authors](https://github.com/wenet-e2e/wespeaker/blob/master/docs/pretrained.md) write that models trained on VoxCeleb follow the license of that dataset, CC BY 4.0. If this matters for your use, go by the stricter one.

## Speech detection { #vad }

!!! info ""
    **stt_ru.vad.VadOptions**

Before recognition the recording is cut into speech segments: many models accept segments of at most 20-30 s. Speech is detected by [Silero VAD](https://github.com/snakers4/silero-vad), and the defaults are those of Silero VAD and onnx-asr.

| Command parameter | `VadOptions` field | Default | Description |
| :---------------- | :----------------- | :------ | :---------- |
| `--vad-threshold` | `threshold` | `0.5` | Speech probability that starts a segment, from 0 to 1 |
| - | `neg_threshold` | `threshold - 0.15` | Probability below which a segment ends |
| `--min-speech-ms` | `min_speech_duration_ms` | `250` | Shortest segment including the padding, ms: shorter ones are dropped |
| `--max-speech-s` | `max_speech_duration_s` | `20` | Longest segment, s: longer ones are cut |
| `--min-silence-ms` | `min_silence_duration_ms` | `100` | Shortest pause that separates segments, ms |
| `--speech-pad-ms` | `speech_pad_ms` | `30` | Padding at the segment edges, ms |

*   A noisy recording gives segments of noise - raise `--vad-threshold`, for example to 0.6.
*   Part of the speech in a noisy recording is lost - increase `--min-silence-ms`, for example to 500.
*   Next to music, such as hold music in a call, the model can write a lone «Да.», «Угу.» or «Ну.» that nobody said. Check such segments by ear.
*   The model misses quiet speech - lower the threshold to 0.35-0.4.
*   Utterances are split into segments that are too short - increase `--min-silence-ms`, for example to 300: segments become longer and subtitles less frequent.
*   `max_speech_duration_s` must be at least one second longer than two `speech_pad_ms`.

``` python
>>> from stt_ru import Transcriber
>>> from stt_ru.vad import VadOptions

>>> transcriber = Transcriber(vad=VadOptions(threshold=0.6, min_silence_duration_ms=300))
```
