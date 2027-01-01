# The transcribe command

!!! info ""
    **stt-ru transcribe**

## Description

The command recognizes speech in files and folders. Without `--output-dir` it prints the result to the console; with it, it saves the result of every file in the chosen [formats](formats.md). The channels of a stereo recording are recognized separately: in a recorded conversation each channel is its own speaker, "Канал 0" and "Канал 1" (Channel 0 and Channel 1). Channels that differ only in loudness and a small delay are recognized once. Mix a stereo recording of one source (a lecture or dictation on a stereo microphone) into one channel with `--mono`: otherwise every phrase comes out twice.

``` bash
stt-ru transcribe call.wav                              # text to the console
stt-ru transcribe call.mp3 -f srt > call.srt            # subtitles to a file
stt-ru transcribe calls/ -o out/                        # txt, srt and json of every file in out/
stt-ru transcribe calls/ -r -o out/ -f srt,ass,csv --summary out/all.csv
stt-ru transcribe calls/ -o out/ --watch --delete-source    # folder monitoring
```

## Files { #input }

*   A file given as an argument is taken with any extension: the format is detected from its content.
*   From a folder, files with audio and video extensions are taken: `.wav`, `.flac`, `.ogg`, `.oga`, `.opus`, `.mp3`, `.m4a`, `.aac`, `.amr`, `.wma`, `.aif`, `.aiff`, `.au`, `.caf`, `.w64`, `.3gp`, `.mp4`, `.mov`, `.mkv`, `.avi`, `.webm` in any case. Hidden files and folders (names starting with a dot) are skipped; `-r` also searches subfolders.
*   One file given by different paths is transcribed once.
*   M4A, AAC, AMR, WMA and the sound of videos are read by ffmpeg (see [Installation](installation.md)).

## Result { #output }

**Without `--output-dir`** the result is printed in one format, txt by default. For several files in a row, txt is printed with a `==> file <==` header before each file, and jsonl and csv with a single header and the file path as given in the arguments; other formats are printed only for one file. Output to a file or a pipe is always UTF-8.

**With `--output-dir`** the result of every file is saved in the `--formats` formats (txt, srt and json by default) under the file name: `calls/2026/a.wav` from the `calls` folder gives `out/2026/a.txt`, `out/2026/a.srt` and `out/2026/a.json`. Each result file is written entirely or not at all. A file that already has all its results is skipped: running again resumes an interrupted batch, and `--overwrite` transcribes such files again. Two files with the same result path (ignoring case) are an error before any work starts, and so with `--summary`; if the result is only printed, such files are transcribed.

**`--summary`** collects the segments of all files transcribed in this run into one CSV or JSONL file with the file path in the first column. If the summary file exists, rows are appended, and the CSV header is written once.

## Parameters

| Parameter | Default | Description |
| :-------- | :------ | :---------- |
| `ПУТЬ...` (paths) | - | Files and folders |
| `-o`, `--output-dir` | - | Folder for the results of every file |
| `-f`, `--formats` | `txt`; `txt,srt,json` with `-o` | Comma-separated formats: `txt`, `json`, `jsonl`, `srt`, `vtt`, `ass`, `csv` |
| `--summary` | - | One `.csv` or `.jsonl` file with the segments of the files of this run |
| `--overwrite` | off | Transcribe files that already have results |
| `-r`, `--recursive` | off | Also search subfolders |
| `--delete-source` | off | Delete a file after transcribing it and writing its results |
| `-j`, `--workers` | `1` | How many files to transcribe at once |
| `--watch` | off | Watch folders and transcribe new files |
| `--interval` | `10` | Pause between folder scans, s |
| `--min-age` | `10` | How many seconds a file must stay unchanged to be taken |
| `--diarize` | off | [Separate speakers](#diarization) in a single-track recording |
| `--speakers` | - | Exact number of speakers in every recording, from 1 to 100; turns on `--diarize` |
| `-q`, `--quiet` | off | Do not print progress; errors are always printed |

The model, device and speech detection parameters (`-m`, `--quantization`, `--model-dir`, `--device`, `--mono`, `--ffmpeg`, `--vad-*`) are shared by all commands and described on the [Models](models.md#options) page. All parameters and files are checked before the model is loaded, including that the output folder and the summary file can be written and the folders given as arguments can be read. An unreadable subfolder is skipped with a message, and the exit code is then 1. If there are no files, the model is not loaded.

## Speaker separation { #diarization }

In a single-track recording, `--diarize` labels segments «Говорящий 1», «Говорящий 2» in order of appearance. A segment where two people speak is split between them by words.

``` bash
stt-ru transcribe meeting.mp3 --diarize
stt-ru transcribe call.wav --mono --speakers 2    # channels mixed, exactly two speakers
```

*   If the number of speakers is known, pass it in `--speakers`: this also finds a person who speaks very little, about 1-2% of the time. A number below the real one merges people. One or two above it does almost no harm but adds extra speakers with a few segments; a much higher number splits people. There can also be fewer speakers than requested: a voice that never outweighs the others does not reach the result.
*   Different channels of a stereo recording already separate speakers: for them `--diarize` only prints a warning. To separate speakers in a mixed recording, use `--mono`. A stereo recording of one source (a podcast, for example) and a recording with an empty second channel are separated as usual.
*   Existing results are not recalculated: to separate speakers in files already transcribed, use `--overwrite`.
*   Models without word times (Whisper) give a whole segment to whoever speaks longest in it.
*   On a CPU transcription with `--diarize` takes about one and a half to two times longer; on an NVIDIA GPU the difference is bigger, since speakers are separated on the CPU. The models it needs are on the [Models](models.md#diarization) page.

Long turns of 2-4 people in a clean recording separate best, even at a low bitrate. Phone arguments, turns shorter than 1-2 s, strong noise and echo separate worse. Short "uh-huh" and "yes" over someone else's speech usually go to the main speaker. In a radio show with calls, «Говорящий N» is not necessarily one person: different callers can get one number, and jingles and ads the host's number.

## Deleting sources { #delete-source }

`--delete-source` deletes a file after all its results and summary rows are written. It needs `--output-dir` or `--summary`, so that the result is not lost. A file that already has results is not deleted: it may be another recording with the same name. A file that changed while it was being transcribed (it is still being copied) is not deleted either. A failed deletion or a changed file is an error of that file.

## Folder monitoring { #watch }

`--watch` scans the folders every `--interval` seconds and takes a file when it has not changed for `--min-age` seconds and a WAV file holds as much data as its header says: this way a recording that is still being copied is not transcribed. A message is printed about an incomplete WAV file while it waits. It needs `--output-dir`, and the paths must be folders. New files do not wait for long files of earlier scans: `-j` files are transcribed at a time.

A file that changed after it was transcribed is transcribed again: its results are overwritten and its rows are appended to the summary file once more. A file that failed to transcribe is retried only after it changes; if its results could not be written (the summary file is open in Excel, the disk is full), the file is retried in the next scan. A missing or unreadable folder and files with the same result names do not stop monitoring, including on restart: a message is printed about them. Monitoring runs until Ctrl+C.

``` bash
stt-ru transcribe /archive/wav -r -o /archive/out -f csv,ass --summary /archive/out/all.csv --watch --delete-source
```

## Progress and exit codes { #exit-codes }

Progress goes to stderr and the console result to stdout (the messages are in Russian):

``` text
Загрузка модели gigaam-v4-e2e-rnnt...
Модель загружена, веса: int8
[1/2] calls/a.wav: фрагментов 5, 15.8 с записи за 0.3 с
[2/2] calls/b.wav: ошибка - ffmpeg не прочитал файл calls/b.wav: Error opening input: Invalid data found when processing input
Готово: распознано 1 из 2, пропущено 0, с ошибкой 1
```

An error in one file does not stop the others. Ctrl+C cancels the queue and waits for the files in progress; a second Ctrl+C exits immediately.

| Code | When |
| :--: | :--- |
| `0` | All files are transcribed or skipped |
| `1` | A file or model loading error, a closed output (for example, a pipe to `head`) |
| `2` | Invalid arguments |
| `130` | Interrupted with Ctrl+C |
