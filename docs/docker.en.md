# Docker

## Images

Images are published to the GitHub Container Registry with every release:

| Image | Platforms | Used for |
| :---- | :-------- | :------- |
| `ghcr.io/sergeyshk/stt-ru:<version>`, `:latest` | linux/amd64, linux/arm64 | CPU |
| `ghcr.io/sergeyshk/stt-ru:<version>-gpu`, `:latest-gpu` | linux/amd64 | NVIDIA GPU |

The image contains stt-ru with all extras (the service, quality evaluation, ffmpeg), the default model and the [speaker separation models](models.md#diarization): the container recognizes speech without network. The default command is `stt-ru serve --host 0.0.0.0`; any `stt-ru` command can be passed instead. The working folder is `/data`, and the user is `stt` with uid 1000.

## Web service

``` bash
docker run -d --name stt-ru -p 8000:8000 -e STT_RU_TOKEN=my-secret-token ghcr.io/sergeyshk/stt-ru
```

The web interface is at `http://<server address>:8000`. The [service](service.md) parameters are passed after the image name together with the command:

``` bash
docker run -d -p 8000:8000 -e STT_RU_TOKEN=my-secret-token ghcr.io/sergeyshk/stt-ru serve --host 0.0.0.0 -j 2 --max-size 1000
```

`docker stop` stops the service cleanly: the image stops with the SIGINT signal, like Ctrl+C. The container state comes from a healthcheck: for `serve` it is the `/healthz` response, and with other commands the container is healthy while it runs.

## Commands for files { #commands }

The folder with recordings is mounted to `/data`:

``` bash
docker run --rm -v "$PWD:/data" ghcr.io/sergeyshk/stt-ru transcribe call.wav
docker run --rm -v "$PWD:/data" ghcr.io/sergeyshk/stt-ru transcribe meeting.mp3 --diarize
docker run --rm -v "$PWD:/data" --user "$(id -u):$(id -g)" ghcr.io/sergeyshk/stt-ru transcribe calls/ -o out/ -f srt,csv
docker run -d -v /archive:/data --user "$(id -u):$(id -g)" ghcr.io/sergeyshk/stt-ru transcribe wav -r -o out --watch --delete-source
```

Commands in the container run as the user with uid 1000. To write results (`-o`, `--summary`) or delete sources in a folder of another user, add `--user "$(id -u):$(id -g)"`.

## Other models { #models }

Other models are downloaded on the first run to `/opt/huggingface` inside the container and disappear with it. To avoid downloading them again after the container is recreated, mount a named volume to `/opt/huggingface`: on the first mount Docker copies the model from the image into it. The volume keeps its files after the image is updated and hides the models of the image. If a new version needs other files - of the default model, speech detection or speaker separation - they are downloaded into the volume, and without network the container or the job fails.

``` bash
docker run -d -p 8000:8000 -e STT_RU_TOKEN=my-secret-token -v stt-models:/opt/huggingface ghcr.io/sergeyshk/stt-ru serve --host 0.0.0.0 -m t-tech/t-one
```

Models downloaded to the volume are fully accessible only to the user who downloaded them. If containers with the same volume run with different `--user` values, or the log shows `Permission denied` for `/opt/huggingface`, open the volume to everyone; repeat the command after downloading a new model:

``` bash
docker run --rm --user 0 --entrypoint chmod -v stt-models:/opt/huggingface ghcr.io/sergeyshk/stt-ru -R a+rwX /opt/huggingface
```

## Docker Compose

`docker/compose.yaml` in the repository runs the service with port 8000, a token and restarts. The token comes from an environment variable or an `.env` file next to the Compose file:

``` bash
echo "STT_RU_TOKEN=my-secret-token" > docker/.env
docker compose -f docker/compose.yaml up -d
```

For the service to separate speakers by default, add the line `command: ["serve", "--host", "0.0.0.0", "--diarize"]` to `compose.yaml`. Information about the models and their licenses is in the image, in the file `/opt/stt-ru/MODELS.md`.

## GPU { #gpu }

The `-gpu` image recognizes speech on NVIDIA GPUs with CUDA 13. It needs:

*   a Turing (compute capability 7.5) or newer GPU: CUDA 13 does not support Maxwell, Pascal and Volta;
*   NVIDIA driver 580 or newer;
*   the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

``` bash
docker run -d --gpus all -p 8000:8000 -e STT_RU_TOKEN=my-secret-token ghcr.io/sergeyshk/stt-ru:latest-gpu
docker compose -f docker/compose.yaml -f docker/compose.gpu.yaml up -d
```

The model in the image has fp16 weights for the GPU; without a GPU the image recognizes speech on the CPU with the same weights, slower than the CPU image. With `--device cpu` and no network, add `--quantization fp16`: the image has no int8 weights.

If the container has no network, set `-e HF_HUB_OFFLINE=1`: it reports missing model files at once, without trying to download them.

## Building an image

``` bash
make docker        # docker build -f docker/Dockerfile -t stt-ru .
make docker-gpu    # docker build -f docker/Dockerfile.gpu -t stt-ru:gpu .
```

The `MODEL` build argument changes the model downloaded into the image; an empty value builds an image without a model. The image commands still use the default model, so the downloaded model is chosen with `-m`:

``` bash
docker build -f docker/Dockerfile --build-arg MODEL=t-tech/t-one -t stt-ru:t-one .
docker run -d -p 8000:8000 -e STT_RU_TOKEN=my-secret-token stt-ru:t-one serve --host 0.0.0.0 -m t-tech/t-one
```
