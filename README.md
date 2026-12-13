# G-Dream

Text to a short, soft, dreamlike film clip, trained from scratch. Built for
Dream, the dream recorder that shows its films through a concrete
diffuser, so the model works at the size the slab can actually resolve:
**112 x 32 pixels, 8 frames a second, 4 seconds**.

Nothing pretrained: own video tokenizer, own BPE over the captions, own
transformer. The architecture is G-Weird's, pointed at video.

- **Tokenizer** (`model/vqvae3d.py`): 3D convolutional VQ-VAE, 32 frames of
  112x32 -> an 8x4x14 grid of ids from a 4096-entry EMA codebook (448 tokens per
  clip). Patch stem, convolutions split into space and time, learned upsampling,
  patch head. Loss is L1 on pixels, on frame-to-frame change and on edges.
- **Generator** (`model/maskgit.py`): 59.5M masked-token transformer over
  `[64 caption tokens | 448 video tokens]`, bidirectional, rotary positions split
  into caption / time / row / column. Classifier-free guidance, caption dropout
  from step zero. A quarter of training examples keep their first frames visible,
  so a clip can be continued from the end of the previous one.
- **Data**: PE-Video (real stock footage with captions) and VidProM (Pika clips
  with the prompts people typed), both CC BY-NC 4.0. Clips are cut on Kaggle CPU
  kernels straight from Hugging Face and stored as JPEG contact strips.

Training runs on Kaggle's two T4s, one process per GPU: reading clips at random
from the input mount and `DataParallel` each cost more than half the speed, so
packs are copied to local disk first, the tokenizer trains two variants side by
side and keeps the better one, and the generator trains under `torchrun`.
Kaggle either starts a session within seconds or leaves it queued for hours, so
`tools/push.py` deletes a new kernel that is still queued after a minute and
pushes it again.

Sound is a second stage (video + caption -> audio tokens on G-Audio's codec) and
is not in this version.

```
data/clips.py            clip pack format: 32 frames of 112x64 as one JPEG strip
data/video.py            video file -> clips (ffmpeg, crop to 1.75:1, windows)
data/captions.py         caption and prompt cleaning, safety filter
data/stream.py           remote tar, member by member, resuming broken connections
model/vqvae3d.py         video tokenizer
model/maskgit.py         generator and sampler
train/train_vqvae.py     tokenizer training
train/tokenize_corpus.py clip packs -> token corpus
train/train_maskgit.py   generator training
train/sample.py          captions -> labelled grids (mp4, webp, sheet), 4 s or continued
train/fleet.py           one process per GPU
kernels/                 Kaggle drivers: prep (CPU), vq, tok, mg, bench (GPU), pipeline (stages in one session)
tools/push.py            builds a self-contained kernel and pushes it
tools/chain.py           after the first run: tokenizes the remaining packs, then generator sessions one after another on two accounts
tools/kg, tools/klog     Kaggle CLI on either account, log of a finished kernel
tools/serve.py           local HTTP server for Dream: a caption in, one clip out as MP4 (CPU, two threads)
tools/export_web.py      ONNX export for the browser (int8-packed weights), checked against PyTorch; Dream serves it
```

```
python tools/push.py prep --name gdream-prep-pe-0 --set 'SHARDS=["train/000020.tar"]' --set 'NAME="gdclips-pe-0"'
python tools/push.py bench --name gdream-bench --gpu --source gdream-prep-pe-0
python tools/push.py vq  --name gdream-vq-2 --gpu --source gdream-prep-pe-0
python tools/push.py tok --name gdream-tok-1 --gpu --source gdream-prep-pe-0 --source gdream-vq-2
python tools/push.py mg  --name gdream-mg-s1 --gpu --source gdream-tok-1
python tools/push.py pipeline --name gdream-run-1 --gpu --source gdream-prep-pe-0
```
