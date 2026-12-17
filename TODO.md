# TODO: Enable Qwen4 vision in production

The live `/v1/models` endpoint reported `vision: false` and `input_modalities: ["text"]`
for `qwen4-35b-a3b-low`. The isolated NASM/PTX encoder and worker passed the RGB
smoke test. No retraining is needed.

- [ ] Update the release build to run `make -C 06-qwen4-cuda vision worker`
      and package both binaries on every deploy.
- [ ] Copy the tested weights from `~/vision-test.hNYHwh/test.vision.bin` to
      `/home/bot/models/qwen4-35b-a3b-q4_0.asmbin.vision.bin` and verify the checksum.
- [ ] Persist both settings in the deployment launcher, resolving the encoder
      path against each new release:
      - `QWEN4_VISION_BIN=<release>/06-qwen4-cuda/build/qwen4-vision`
      - `QWEN4_VISION_WEIGHTS=/home/bot/models/qwen4-35b-a3b-q4_0.asmbin.vision.bin`
- [ ] Recheck free VRAM. If GPU 0 is still tight, use an encoder-only launcher
      with `CUDA_VISIBLE_DEVICES=1` and point `QWEN4_VISION_BIN` at it.
      Keep the text worker on GPU 0.
- [ ] Verify the launcher can read the weights and execute the encoder. Keep
      the previous release available for rollback, then restart the service.
- [ ] Confirm `/v1/models` reports `capabilities.vision: true` and
      `input_modalities: ["text", "image"]` for `qwen4-35b-a3b-low`.
- [ ] Test image and text-only requests through `/v1/chat/completions`.
- [ ] Refresh MobileCode and confirm the **Text only** badge disappears.
- [ ] Repeat the API checks after the next deployment to verify persistence.
