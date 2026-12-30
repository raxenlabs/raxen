<p align="center">
  <img src="assets/raxen-hero.svg" alt="Raxen-v3" width="100%">
</p>

<p align="center">
  <b>Small, fast language understanding for smart-home voice assistants.</b><br>
  Runs offline on a normal CPU in about 4 ms per sentence.
</p>

<p align="center">
  <a href="https://raxen-demo.vercel.app/"><img alt="Try it live" src="https://img.shields.io/badge/try_it-live_demo-0e7490?style=flat-square&labelColor=0b1424"></a>
  <a href="https://huggingface.co/raxenlabs/Raxen-v3"><img alt="Hugging Face" src="https://img.shields.io/badge/%F0%9F%A4%97_hugging_face-Raxen--v3-0b1424?style=flat-square"></a>
  <a href="#licence"><img alt="Licence CC BY-NC 4.0" src="https://img.shields.io/badge/licence-CC_BY--NC_4.0-0b1424?style=flat-square"></a>
</p>

---

Raxen-v3 is a small encoder model built from scratch. Give it a request like
*"dim the kitchen lights and lock the back door"* and it tells you what the person wants:
the kind of sentence, each action, and details such as the room, a time or a temperature.

```python
>>> raxen("dim the kitchen lights to 30 and lock the front door")
{'text': 'dim the kitchen lights to 30 and lock the front door',
 'type': 'command',
 'frames': [{'domain': 'lights', 'action': 'set',
             'slots': {'room': 'kitchen', 'device': 'lights', 'level': '30'}},
            {'domain': 'lock', 'action': 'lock', 'slots': {'device': 'front door'}}]}
```

| | |
|---|---|
| **Parameters** | 11.1M |
| **Model file** | 42 MB (ONNX) |
| **Speed** | ~4 ms per sentence on one CPU thread |
| **Requests per sentence** | up to 4 |
| **Runs on** | any CPU, offline, no GPU needed |

## The result

We trained Raxen-v3 and Google's ELECTRA-Small on the same data.
**Raxen came out ahead on every test**, and it is 19% smaller.

<p align="center">
  <img src="assets/result-bars.svg" alt="Exact match. Test: Raxen-v3 82.41% vs ELECTRA-Small 82.25%. Speech-style test: 82.13% vs 81.46%. Validation: 85.00% vs 83.83%." width="100%">
</p>

| | Raxen-v3 | ELECTRA-Small |
|---|---|---|
| Parameters | **11.1M** | 13.6M |
| Model size (fp32) | **42 MB** | 52 MB |
| Speed · one sentence, one CPU thread | **4.2 ms** | 5.3 ms |
| Test | **82.41%** | 82.25% |
| Speech-style test | **82.13%** | 81.46% |
| Validation | **85.00%** | 83.83% |
| Starting point | own pre-training, from scratch | Google's pre-trained weights |

Exact match means the whole answer has to be right: the type, every request in the sentence,
and every detail. The test set has 2,535 sentences neither model saw during training.
The speech-style test is the same set in lowercase with no punctuation, the way voice input
usually arrives.

- Both models were fine-tuned on the same data for the same number of epochs, twice each.
  The run we kept was chosen by its validation score alone. Test scores played no part in the choice.
- Speed was timed the same way for both, as ONNX, on the same laptop CPU.

<p align="center">
  <img src="assets/raxen-race.svg" alt="Speed race: 200 sentences on one CPU thread. Raxen-v3 0.84 s, ELECTRA-Small 1.06 s." width="100%">
</p>

## What Raxen understands

<p align="center">
  <img src="assets/raxen-demo-0.svg" alt="Raxen-v3 reading: dim the kitchen lights to 30 and lock the front door" width="100%">
</p>
<p align="center">
  <img src="assets/raxen-demo-2.svg" alt="Raxen-v3 reading: set a timer for ten minutes and remind me to call mom at 6" width="100%">
</p>
<p align="center">
  <img src="assets/raxen-demo-3.svg" alt="Raxen-v3 reading: it is freezing in here" width="100%">
</p>

Every example above is the released model's real output.
Try your own sentences in the **[live demo](https://raxen-demo.vercel.app/)**.

## Quickstart

**1. Get the code and install three small packages.**

```bash
git clone https://github.com/raxenlabs/raxen
cd raxen
pip install -r requirements.txt
```

**2. Download the model file** (42 MB) from Hugging Face into the same folder.

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('raxenlabs/Raxen-v3', allow_patterns=['raxen-v3.onnx', 'config.json'], local_dir='.')"
```

**3. Use it.**

```python
from raxen import Raxen

raxen = Raxen()
print(raxen("turn off the kitchen lights and lock the back door"))
```

```python
{'text': 'turn off the kitchen lights and lock the back door',
 'type': 'command',
 'frames': [{'domain': 'lights', 'action': 'turn_off', 'slots': {'room': 'kitchen', 'device': 'lights'}},
            {'domain': 'lock', 'action': 'lock', 'slots': {'device': 'back door'}}]}
```

For many sentences at once, use `raxen.batch([...])`. It returns one answer per sentence and is
faster than calling them one by one. After the download, no internet connection is needed.

**Try it in your terminal:**

```bash
python examples/try_raxen.py
```

```
you> set the bedroom to 21 and close the blinds
  type: command  (2 requests, 3.7 ms)
  - climate: set  [room=bedroom, temperature=21]
  - blinds: close  [device=blinds]
```

## Output format

Every sentence gets one **type**. Each request in it is a **frame** with a **domain**, an
**action** and its **details** (slots). A sentence holds 0 to 4 frames.

| Type | Meaning |
|---|---|
| `command` | asks for something to happen |
| `query` | asks about the state of something |
| `implicit` | hints at a need ("it's cold in here") |
| `statement` | says something without asking |
| `followup` | corrects or answers the last turn |
| `chitchat` | small talk |
| `out_of_scope` | not about the home |

**25 domains:** alarm · all_devices · blinds · camera · climate · coffee_maker · context ·
dishwasher · dryer · energy · fan · fridge · garage_door · irrigation · kettle · lights · lock ·
media · microwave · oven · plug · scene · timer · tv · washer

**40 actions** and **27 kinds of detail** (room, device, level, time, temperature and more).
The full lists are in [`labels.json`](labels.json).

<details>
<summary><b>One example per domain</b></summary>

| Domain | Example | Result |
|---|---|---|
| alarm | turn on the security alarm | arm · device=security alarm |
| all_devices | turn everything off | turn_off · scope=everything |
| blinds | open the bedroom blinds halfway | set · room=bedroom, device=blinds, level=halfway |
| camera | show me the front door camera | open · device=front door camera |
| climate | set the thermostat to 22 | set · device=thermostat, temperature=22 |
| coffee_maker | make me a coffee | start |
| context | do that again | repeat (followup) |
| dishwasher | start the dishwasher | start · device=dishwasher |
| dryer | how long is left on the dryer | query · device=dryer |
| energy | how much power did we use today | query · attribute=power, date=today |
| fan | turn on the fan in the bedroom | turn_on · device=fan, room=bedroom |
| fridge | is the fridge door open | query · device=fridge |
| garage_door | close the garage door | close · room=garage, device=door |
| irrigation | water the garden for 10 minutes | start · zone=garden, duration=10 minutes |
| kettle | boil the kettle | start · device=kettle |
| lights | dim the kitchen lights to 30 | set · room=kitchen, device=lights, level=30 |
| lock | lock the front door | lock · device=front door |
| media | play some jazz in the living room | play · media=jazz, room=living room |
| microwave | heat it up for two minutes in the microwave | start · duration=two minutes, device=microwave |
| oven | preheat the oven to 200 | set · device=oven, temperature=200 |
| plug | switch off the heater plug | turn_off · device=heater plug |
| scene | start movie night | activate · scene=movie night |
| timer | set a timer for ten minutes | create · time=ten minutes |
| tv | turn the tv to channel 5 | set · device=tv, channel=5 |
| washer | run the washer on a quick wash | start · device=washer, mode=quick wash |

</details>

## Benchmarks

Raxen never saw these public test sets. They check that it stays quiet when a request isn't
for the home, and acts when it is.

| Public test | Raxen-v3 | ELECTRA-Small |
|---|---|---|
| CLINC150 · off-topic requests declined | **91.9%** | 91.3% |
| CLINC150 · home requests accepted | **98.7%** | 98.0% |
| BANKING77 · banking requests declined | **96.9%** | 94.9% |

Check Raxen's numbers yourself:

```bash
pip install datasets
python benchmarks/clinc150.py
python benchmarks/banking77.py
```

## Inside Raxen

Raxen-v3 is a small encoder. It reads the whole sentence in one go and returns the type,
the requests and every detail from that single pass.

| Spec | Raxen-v3 |
|---|---|
| Type | Encoder (reads the whole sentence at once) |
| Layers | 8 |
| Hidden size | 256 |
| Attention heads | 8 |
| Vocabulary | 16,000, own tokenizer |
| Longest input | 64 tokens (about 45 words) |
| Parameters | 11.1M (42 MB) |
| Training | Pre-trained from scratch, then fine-tuned for home requests |

## Limitations

- Raxen is tuned for everyday home language. Rare words, brand-new slang or heavy misspellings
  can lower its accuracy a little.
- English only, and one sentence can hold up to 4 actions. Longer or multi-language requests
  need to be split first.

## Files

| File | What it is |
|---|---|
| `raxen.py` | The runtime: loads the model and turns its output into the result above |
| `tokenizer.json` | Raxen's own tokenizer |
| `labels.json` | All types, domains, actions and detail names |
| `examples/try_raxen.py` | Type sentences in your terminal and see the result |
| `benchmarks/` | CLINC150 and BANKING77 checks |
| `raxen-v3.onnx` | The model itself. Download it from [Hugging Face](https://huggingface.co/raxenlabs/Raxen-v3) (step 2 above) |

## Licence

Copyright © 2026 Ravindu Senanayake.<br>
Raxen-v3 is licensed under the [Creative Commons Attribution-NonCommercial 4.0 International Licence (CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/).<br>
Raxen™ and the Raxen logo are trademarks of Ravindu Senanayake. This licence does not grant permission to use these trademarks.<br>
The training data is private and is not released.

Commercial use needs a separate licence. Email [raxenlabs@gmail.com](mailto:raxenlabs@gmail.com).
