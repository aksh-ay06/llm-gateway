"""The workload: which questions the load test asks, and how often. See locustfile.py for the
traffic model. Kept apart from Locust so it can be imported without gevent's monkey-patching."""

from __future__ import annotations

import os
import random

TOPICS = [
    "CPAP for obstructive sleep apnea", "home oxygen", "knee orthoses", "power wheelchairs", "insulin pumps",
    "continuous glucose monitors", "bariatric surgery", "cochlear implants", "TENS units", "hospital beds",
    "transcatheter aortic valve replacement", "cardiac rehabilitation", "PET scans for cancer", "ambulance transport",
    "hyperbaric oxygen therapy", "lung volume reduction surgery", "bone density studies", "colorectal cancer screening",
    "acupuncture for low back pain", "deep brain stimulation", "negative pressure wound therapy", "speech generating devices",
    "pneumatic compression devices", "intravenous immune globulin", "home health services", "lumbar artificial discs",
    "cataract surgery", "allogeneic stem cell transplant", "implantable defibrillators", "ventricular assist devices",
    "therapeutic shoes for diabetics", "external infusion pumps", "electrical bone growth stimulators", "sacral nerve stimulation",
    "photodynamic therapy", "carotid artery stenting", "vagus nerve stimulation", "outpatient pulmonary rehabilitation",
    "screening mammography", "kidney dialysis at home",
]
KINDS = [
    "Is {t} covered by Medicare?",
    "What documentation is required for {t}?",
    "Which diagnosis codes support coverage of {t}?",
    "How often can {t} be billed?",
    "What are the coverage criteria for {t}?",
    "Does {t} need prior authorization?",
    "Which NCD covers {t}?",
    "When was the coverage policy for {t} last updated?",
    "Are there frequency limits on {t}?",
    "What are common reasons claims for {t} are denied?",
]
INTENTS = [k.format(t=t) for t in TOPICS for k in KINDS]
_weights = [1 / (i + 1) ** 1.1 for i in range(len(INTENTS))]
_rng = random.Random(int(os.environ.get("LOCUST_SEED", "7")))
_order = list(range(len(INTENTS)))
_rng.shuffle(_order)  # popularity is not tied to topic order


def wording(q: str, r: random.Random) -> str:
    v = r.random()
    if v < 0.5:
        return q
    if v < 0.8:
        return q.lower().rstrip("?")
    return r.choice(["Please tell me: ", "Can you tell me ", "Quick question: "]) + q[0].lower() + q[1:]


def next_question(r: random.Random) -> str:
    if r.random() < 0.15:
        return f"Claim {r.randrange(10**8, 10**9)}: is the billed {r.choice(TOPICS)} covered?"
    return wording(INTENTS[_order[r.choices(range(len(INTENTS)), _weights)[0]]], r)
