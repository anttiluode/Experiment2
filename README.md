# Experiment2 — a self-created gallery

Edit: Chat insta was taking shortcuts. Astra 6.3 is fixing them in Experiment4

![pic](painter.png)

An open spatial world with Qwen3, DeiT and SDXL-Turbo. Derived from Experiment. The creature can leave the ring, return, or change its visual environment.

## Run
Install CUDA PyTorch as appropriate, then:
```
pip install -r requirements.txt
pip install diffusers accelerate safetensors
python live.py --photos photos --eye_gain 0.12
```
Put at least four real object photos in photos first. Open http://127.0.0.1:7861 after calibration. Initial model downloads and five-block calibration can take time.

Qwen may emit /paint or /repaint on a line by itself. Paint adds a canvas two units ahead (maximum ten additions); repaint replaces the most central visible canvas. No periodic automatic painting. Default cooldown 60 seconds. Pictures and positions persist in world/; use the same starting photos on restart. The diffusion prompt is always "a photo of a thing" at runtime; five rotated conditioning blocks carry the gist. Real/shuffled controls and blind Qwen input are inherited. Exact visual lookahead is default. Zero mode disables painting. Paint events go to world/paint.jsonl.

## Limitations
Experimental conditioning alignment, not a replication of the paper's SDXL Jacobian experiment. Uses shared ImageNet labels and prompt activation blocks; held-out cosine is logged, not image semantic accuracy. Calibration is repeated at startup. No img2img yet. Qwen may never issue a valid paint command. Painting pauses movement. CPU offload does not guarantee fit in 12 GB. The minimap has a fixed extent; an agent can leave the displayed area. Full execution not tested. No evidence yet of semantic transfer or autonomous intention.
