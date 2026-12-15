"""Build a self-contained interview dashboard from tracked result JSON files."""

# ruff: noqa: E501

from __future__ import annotations

import json
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "results"
OUT = ROOT / "docs" / "interview-dashboard.html"

MODEL_KEYS = {
    "local": "local:/models/Qwen3.5-4B.Q4_K_M.gguf",
    "gemini": "opencode:opencode-go/gemini-decision-1",
    "jev": "opencode:opencode-go/jev-1.14",
}

DEFECT_LABELS = {
    "missing_empathy": "Empati eksikliği",
    "missing_verification": "Kimlik doğrulama yok",
    "wrong_policy": "Yanlış politika",
    "premature_close": "Erken kapatma",
    "overtalk": "Aşırı konuşma",
}

SCENARIO_LABELS = {
    "billing_dispute": "Fatura itirazı",
    "internet_outage": "İnternet kesintisi",
    "tariff_change": "Tarife değişikliği",
    "device_installment": "Cihaz taksiti",
    "cancellation_retention": "İptal / elde tutma",
    "number_portability": "Numara taşıma",
    "roaming_charge": "Roaming ücreti",
    "sim_loss": "SIM kaybı",
    "payment_arrangement": "Ödeme planı",
    "fair_usage": "Adil kullanım",
    "device_warranty": "Cihaz garantisi",
    "e_invoice": "E-fatura",
    "complaint_escalation": "Şikâyet eskalasyonu",
    "vulnerable_customer": "Erişilebilirlik / savunmasız müşteri",
}


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8-sig"))


def load_rows(name: str) -> list[dict]:
    return [
        json.loads(line)
        for line in (RESULTS / name).read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def normalize_model(model: str) -> str | None:
    if model.startswith("local:"):
        return "local"
    if "gemini-decision-1" in model:
        return "gemini"
    if "jev-1.14" in model:
        return "jev"
    return None


def parse_detection(value: str) -> tuple[int, int, float]:
    detected, total = value.split("/")
    return int(detected), int(total), int(detected) / int(total)


def build_data() -> dict:
    compare = load("pair_judge_local_vs_decision_40pairs_v0.1.5.json")
    local_analysis = load("pair_judge_local_40pairs_analysis_v0.1.5.json")
    decision = load("pair_judge_decision_v0.1.3.json")
    self_consistency = load("self_consistency_decision_models_v0.1.3.json")
    prompt = load("prompt_stability_decision_models_v0.1.3.json")
    temperature = load("temperature_stability_local_4b_v0.1.5.json")
    compliance = load("compliance_v0.1.3.json")
    hybrid = load("hybrid_judges_v0.1.6.json")
    expanded = load("expanded_decision_120pairs_v0.1.7.json")

    rows = load_rows("pair_judge_local_40pairs_v0.1.5_rows.jsonl")
    rows += load_rows("pair_judge_decision_v0.1.3_rows.jsonl")

    scores: dict[str, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    meta: dict[str, dict] = {}
    for row in rows:
        model = normalize_model(row["model"])
        if model is None:
            continue
        scores[row["pair_id"]][model][row["condition"]] = float(row["overall"])
        meta[row["pair_id"]] = {
            "scenario": row.get("scenario", ""),
            "defect": row.get("defect", ""),
        }

    pairs = []
    for pair_id in sorted(meta):
        item = {
            "pair_id": pair_id,
            "number": int(pair_id.split("_")[-1]) + 1,
            "scenario": meta[pair_id]["scenario"],
            "scenario_label": SCENARIO_LABELS.get(
                meta[pair_id]["scenario"], meta[pair_id]["scenario"]
            ),
            "defect": meta[pair_id]["defect"],
            "defect_label": DEFECT_LABELS.get(meta[pair_id]["defect"], meta[pair_id]["defect"]),
            "models": {},
        }
        for model in MODEL_KEYS:
            values = scores[pair_id][model]
            clean = values.get("clean")
            defect = values.get("defect")
            item["models"][model] = {
                "clean": round(clean, 4) if clean is not None else None,
                "defect": round(defect, 4) if defect is not None else None,
                "delta": round(clean - defect, 4)
                if clean is not None and defect is not None
                else None,
                "correct": bool(clean is not None and defect is not None and clean > defect),
            }
        pairs.append(item)

    models = {}
    display = {
        "local": {
            "label": "Yerel Qwen3.5-4B",
            "short": "4B",
            "note": "CPU · Docker · llama.cpp",
            "color": "#2dd4bf",
        },
        "gemini": {
            "label": "Gemini Decision 1",
            "short": "Gemini",
            "note": "OpenCode Go decision model",
            "color": "#60a5fa",
        },
        "jev": {
            "label": "Jev 1.14",
            "short": "Jev",
            "note": "OpenCode Go decision model",
            "color": "#fbbf24",
        },
    }
    for key, model_key in MODEL_KEYS.items():
        raw = compare["models"][model_key]
        detected, total, rate = parse_detection(raw["detection"])
        by_defect_raw = (
            local_analysis["by_defect"][model_key]
            if key == "local"
            else decision["by_defect"][model_key]
        )
        by_defect = {}
        for defect, values in by_defect_raw.items():
            d, t, r = parse_detection(values["detection"])
            by_defect[defect] = {
                "label": DEFECT_LABELS.get(defect, defect),
                "detected": d,
                "total": t,
                "rate": round(r, 4),
                "delta": values["mean_delta"],
                "clean": values["mean_clean"],
                "defect_mean": values["mean_defect"],
            }
        models[key] = {
            **display[key],
            "clean": raw["mean_clean"],
            "defect": raw["mean_defect"],
            "delta": raw["mean_delta"],
            "detected": detected,
            "total": total,
            "rate": round(rate, 4),
            "by_defect": by_defect,
        }

    local_vs = compare["local_vs_decision"]
    comparisons = {
        "gemini": local_vs[
            "local:/models/Qwen3.5-4B.Q4_K_M.gguf vs opencode:opencode-go/gemini-decision-1"
        ],
        "jev": local_vs["local:/models/Qwen3.5-4B.Q4_K_M.gguf vs opencode:opencode-go/jev-1.14"],
    }

    stability = {
        "repeat": self_consistency["models"],
        "prompt": prompt["models"],
        "temperature": temperature,
    }

    asr = {
        "small": {
            "label": "faster-whisper small",
            "wideband": {"wer": 7.95, "cer": 1.32},
            "telephone": {"wer": 11.76, "cer": 2.73},
            "color": "#94a3b8",
        },
        "turbo": {
            "label": "faster-whisper large-v3-turbo",
            "wideband": {"wer": 1.79, "cer": 0.38},
            "telephone": {"wer": 3.87, "cer": 1.36},
            "color": "#2dd4bf",
        },
    }

    call = compliance["call_level"]
    task = compliance["task_level"]
    compliance_data = {
        "clean_calls": {
            "flagged": call["clean_flagged"],
            "total": call["clean_total"],
        },
        "clean_tasks": {
            "flagged": task["clean_flagged"],
            "total": task["clean_total"],
        },
        "verification": {
            "detected": call["missing_verification_detected"],
            "total": call["missing_verification_injected"],
        },
        "policy": {
            "detected": call["wrong_policy_detected"],
            "total": call["wrong_policy_injected"],
        },
    }

    hybrid_data = {
        "single": {
            key: {
                "detected": value["detected"],
                "rate": value["detection_rate"],
                "delta": value["mean_delta"],
            }
            for key, value in hybrid["single_models"].items()
        },
        "mean": hybrid["hybrids"]["mean_all"],
        "median": hybrid["hybrids"]["median_all"],
        "majority": hybrid["votes"]["majority"],
        "any": hybrid["votes"]["any"],
        "consensus": hybrid["votes"]["consensus"],
        "compliance": hybrid["compliance"],
        "with_compliance": hybrid["hybrids_with_compliance"],
        "coverage": hybrid["coverage"],
    }

    expanded_data = {
        "n_pairs": expanded["n_pairs"],
        "n_calls": expanded["n_calls"],
        "seed": expanded["seed"],
        "single": expanded["single_models"],
        "mean": expanded["mean_gemini_jev"],
        "compliance": expanded["compliance"],
        "with_compliance": expanded["with_compliance"],
        "votes": expanded["votes"],
        "coverage_overlap": expanded["coverage_overlap"],
    }

    return {
        "meta": {
            "version": "0.1.8",
            "generated_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
            "pairs": len(pairs),
            "calls": len(pairs) * 2,
            "scenarios": 14,
            "defects": len(DEFECT_LABELS),
        },
        "models": models,
        "comparisons": comparisons,
        "overlap": compare["detection_overlap"],
        "pairs": pairs,
        "stability": stability,
        "asr": asr,
        "compliance": compliance_data,
        "hybrid": hybrid_data,
        "expanded": expanded_data,
        "defects": DEFECT_LABELS,
        "scenarios": SCENARIO_LABELS,
    }


HTML = r"""<!DOCTYPE html>
<html lang="tr" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>tr-callqa-lab — Mülakat Panosu</title>
<style>
:root{
  --bg:#070d18; --bg2:#0a1222; --panel:#0f172a; --panel2:#111c31;
  --text:#e5edf8; --muted:#94a3b8; --line:#1e293b;
  --teal:#2dd4bf; --blue:#60a5fa; --amber:#fbbf24; --rose:#fb7185; --violet:#a78bfa;
  --shadow:0 24px 70px rgba(0,0,0,.34);
}
[data-theme="light"]{
  --bg:#f4f7fb; --bg2:#eef3f9; --panel:#ffffff; --panel2:#f1f5f9;
  --text:#0f172a; --muted:#5b6b80; --line:#e2e8f0;
  --shadow:0 22px 60px rgba(15,23,42,.10);
}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{
  margin:0; background:radial-gradient(1200px 700px at 80% -10%, rgba(45,212,191,.13), transparent 60%),
  radial-gradient(900px 600px at 0% 100%, rgba(96,165,250,.10), transparent 55%), var(--bg);
  color:var(--text); font-family:Inter, "Segoe UI", system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
  font-size:15px; line-height:1.55; transition:background .25s,color .25s;
}
a{color:var(--teal);text-decoration:none}
button{font-family:inherit}
.sidebar{
  position:fixed; inset:0 auto 0 0; width:258px; padding:26px 18px 22px;
  background:linear-gradient(180deg, rgba(15,23,42,.96), rgba(8,14,26,.96));
  border-right:1px solid var(--line); z-index:20; display:flex; flex-direction:column; gap:20px;
}
[data-theme="light"] .sidebar{background:linear-gradient(180deg,#fff,#f6f9fd)}
.brand{display:flex;align-items:center;gap:12px;padding:0 8px}
.logo{width:40px;height:40px;border-radius:13px;background:conic-gradient(from 220deg,var(--teal),var(--blue),var(--violet),var(--teal));display:grid;place-items:center;color:#04111c;font-weight:900;font-size:16px;box-shadow:0 8px 24px rgba(45,212,191,.25)}
.brand h1{font-size:15px;margin:0;letter-spacing:.01em}
.brand p{margin:2px 0 0;color:var(--muted);font-size:11.5px}
.nav{display:flex;flex-direction:column;gap:4px;margin-top:4px}
.nav a{display:flex;align-items:center;gap:11px;padding:10px 12px;border-radius:11px;color:var(--muted);font-size:13.5px;font-weight:600;transition:.2s}
.nav a:hover{background:rgba(148,163,184,.08);color:var(--text)}
.nav a.active{background:linear-gradient(90deg,rgba(45,212,191,.16),rgba(96,165,250,.08));color:var(--text);box-shadow:inset 0 0 0 1px rgba(45,212,191,.20)}
.nav .ico{width:18px;text-align:center;opacity:.85}
.side-foot{margin-top:auto;padding:14px 10px 0;border-top:1px solid var(--line);color:var(--muted);font-size:11.5px}
.side-foot b{color:var(--text)}
.main{margin-left:258px;padding:28px 42px 64px;max-width:1500px}
.topbar{display:flex;align-items:flex-start;justify-content:space-between;gap:20px;margin-bottom:26px}
.topbar h2{font-size:clamp(24px,3vw,38px);line-height:1.12;margin:0 0 8px;letter-spacing:-.03em}
.topbar p{margin:0;color:var(--muted);max-width:760px}
.badge-row{display:flex;flex-wrap:wrap;gap:8px;margin-top:14px}
.badge{display:inline-flex;align-items:center;gap:7px;border:1px solid var(--line);background:var(--panel);padding:6px 10px;border-radius:999px;font-size:11.5px;color:var(--muted);font-weight:650}
.badge .dot{width:7px;height:7px;border-radius:50%;background:var(--teal)}
.badge.warn .dot{background:var(--amber)}
.badge.rose .dot{background:var(--rose)}
.tools{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.icon-btn{border:1px solid var(--line);background:var(--panel);color:var(--text);border-radius:11px;padding:9px 12px;cursor:pointer;font-size:12.5px;font-weight:700;transition:.2s}
.icon-btn:hover{border-color:rgba(45,212,191,.5);transform:translateY(-1px)}
.page{display:none}
.page.active{display:block;animation:rise .35s ease both}
@keyframes rise{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:none}}
.grid{display:grid;gap:16px}
.kpis{grid-template-columns:repeat(4,minmax(0,1fr));margin-bottom:18px}
.kpi{background:linear-gradient(180deg,var(--panel),var(--panel2));border:1px solid var(--line);border-radius:18px;padding:18px 18px 16px;box-shadow:var(--shadow);position:relative;overflow:hidden}
.kpi:after{content:"";position:absolute;inset:auto -30px -50px auto;width:120px;height:120px;border-radius:50%;background:radial-gradient(circle,rgba(45,212,191,.12),transparent 65%)}
.kpi .label{color:var(--muted);font-size:12px;font-weight:700;letter-spacing:.04em;text-transform:uppercase}
.kpi .value{font-size:clamp(28px,3.4vw,46px);font-weight:850;letter-spacing:-.04em;line-height:1.05;margin:8px 0 4px}
.kpi .sub{color:var(--muted);font-size:12.5px}
.card{background:linear-gradient(180deg,var(--panel),var(--panel2));border:1px solid var(--line);border-radius:20px;padding:22px;box-shadow:var(--shadow)}
.card h3{margin:0 0 4px;font-size:17px;letter-spacing:-.01em}
.card .hint{color:var(--muted);font-size:12.5px;margin:0 0 18px}
.two{grid-template-columns:1.15fr .85fr}
.three{grid-template-columns:repeat(3,minmax(0,1fr))}
.one-two{grid-template-columns:1.4fr .6fr}
.bar-row{display:grid;grid-template-columns:150px 1fr 74px;gap:12px;align-items:center;margin:11px 0}
.bar-label{font-size:12.5px;color:var(--text);font-weight:650;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.bar-label small{display:block;color:var(--muted);font-weight:500;font-size:10.5px}
.bar-track{height:11px;border-radius:999px;background:rgba(148,163,184,.12);overflow:hidden;border:1px solid rgba(148,163,184,.08)}
.bar-fill{height:100%;border-radius:999px;transition:width .7s cubic-bezier(.2,.8,.2,1);background:linear-gradient(90deg,var(--teal),var(--blue))}
.bar-value{text-align:right;font-variant-numeric:tabular-nums;font-size:12.5px;font-weight:750;color:var(--text)}
.legend{display:flex;gap:14px;flex-wrap:wrap;color:var(--muted);font-size:12px;margin-top:12px}
.legend span{display:inline-flex;align-items:center;gap:6px}
.legend i{width:9px;height:9px;border-radius:50%;display:inline-block}
.table-wrap{overflow:auto;border:1px solid var(--line);border-radius:14px;max-height:470px}
table{width:100%;border-collapse:collapse;font-size:12.5px;min-width:720px}
th,td{padding:10px 12px;text-align:left;border-bottom:1px solid var(--line);white-space:nowrap}
th{position:sticky;top:0;background:var(--panel);z-index:2;color:var(--muted);font-size:10.5px;text-transform:uppercase;letter-spacing:.06em}
tbody tr:hover{background:rgba(45,212,191,.05)}
td.num{text-align:right;font-variant-numeric:tabular-nums}
.pill{display:inline-flex;align-items:center;gap:5px;border-radius:999px;padding:3px 8px;font-size:10.5px;font-weight:750;border:1px solid var(--line)}
.pill.ok{color:var(--teal);border-color:rgba(45,212,191,.35);background:rgba(45,212,191,.08)}
.pill.bad{color:var(--rose);border-color:rgba(251,113,133,.35);background:rgba(251,113,133,.08)}
.pill.neutral{color:var(--muted);background:rgba(148,163,184,.08)}
.segmented{display:inline-flex;gap:4px;background:rgba(148,163,184,.09);border:1px solid var(--line);padding:4px;border-radius:12px}
.segmented button{border:0;background:transparent;color:var(--muted);padding:8px 12px;border-radius:9px;cursor:pointer;font-size:12px;font-weight:750;transition:.2s}
.segmented button.active{background:var(--panel);color:var(--text);box-shadow:0 4px 14px rgba(0,0,0,.2)}
[data-theme="light"] .segmented button.active{box-shadow:0 4px 14px rgba(15,23,42,.08)}
.controls{display:flex;gap:10px;flex-wrap:wrap;align-items:center;justify-content:space-between;margin-bottom:16px}
.controls .left,.controls .right{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
select,input[type="search"]{background:var(--panel);border:1px solid var(--line);color:var(--text);border-radius:10px;padding:9px 11px;font-size:12.5px;outline:none}
select:focus,input:focus{border-color:rgba(45,212,191,.6)}
.check{display:inline-flex;align-items:center;gap:7px;color:var(--muted);font-size:12px;font-weight:650;cursor:pointer}
input[type="checkbox"]{accent-color:var(--teal)}
.donut-wrap{display:flex;align-items:center;gap:22px;flex-wrap:wrap}
.donut{width:190px;height:190px;flex:0 0 auto}
.donut text{fill:var(--text);font-family:inherit}
.donut .center{font-size:26px;font-weight:850}
.donut .small{font-size:10px;fill:var(--muted)}
.donut-legend{display:flex;flex-direction:column;gap:10px;min-width:180px}
.donut-legend div{display:flex;align-items:center;gap:9px;color:var(--muted);font-size:12.5px}
.donut-legend b{color:var(--text);margin-left:auto;font-variant-numeric:tabular-nums}
.dot{width:9px;height:9px;border-radius:50%;display:inline-block;flex:0 0 auto}
.note{border-left:3px solid var(--teal);padding:12px 14px;background:rgba(45,212,191,.06);border-radius:0 12px 12px 0;color:var(--muted);font-size:13px}
.note b{color:var(--text)}
.insight-grid{grid-template-columns:repeat(3,minmax(0,1fr));margin-top:16px}
.insight{border:1px solid var(--line);border-radius:16px;padding:16px;background:var(--panel)}
.insight .tag{font-size:10px;text-transform:uppercase;letter-spacing:.08em;color:var(--teal);font-weight:800}
.insight h4{margin:7px 0 6px;font-size:14px}
.insight p{margin:0;color:var(--muted);font-size:12.5px}
details{border:1px solid var(--line);border-radius:13px;padding:0 14px;margin:9px 0;background:var(--panel)}
details[open]{background:linear-gradient(180deg,var(--panel),var(--panel2))}
summary{cursor:pointer;padding:13px 0;font-weight:750;font-size:13.5px;list-style:none}
summary::-webkit-details-marker{display:none}
summary:after{content:"+";float:right;color:var(--teal);font-weight:900}
details[open] summary:after{content:"–"}
details p,details ul{margin:0 0 14px;color:var(--muted);font-size:12.8px}
details ul{padding-left:18px}
.pitch{background:linear-gradient(135deg,rgba(45,212,191,.12),rgba(96,165,250,.08));border:1px solid rgba(45,212,191,.25);border-radius:18px;padding:20px;font-size:14px;line-height:1.7}
.pitch p{margin:0 0 12px}
.pitch p:last-child{margin:0}
.copy-btn{margin-top:12px}
.asr-hero{display:flex;gap:18px;align-items:flex-end;flex-wrap:wrap;margin:4px 0 20px}
.asr-hero>div{min-width:0}
.asr-big{font-size:clamp(30px,3.6vw,52px);font-weight:900;letter-spacing:-.05em;line-height:.95;white-space:nowrap}
.asr-big span{font-size:16px;letter-spacing:0;color:var(--muted);font-weight:700;margin-left:4px}
.asr-sub{color:var(--muted);font-size:12.5px;margin-top:8px}
.quality{display:flex;gap:10px;flex-wrap:wrap;margin-top:14px}
.qchip{border:1px solid var(--line);border-radius:999px;padding:6px 10px;font-size:11px;color:var(--muted)}
.blocker{border:1px solid var(--line);border-radius:16px;padding:17px;background:var(--panel)}
.blocker h4{margin:0 0 6px;font-size:14px}
.blocker p{margin:0;color:var(--muted);font-size:12.5px}
.blocker .status{display:inline-block;margin-bottom:10px;font-size:10px;font-weight:800;letter-spacing:.07em;text-transform:uppercase;color:var(--amber)}
.footer{margin-top:34px;padding-top:18px;border-top:1px solid var(--line);display:flex;justify-content:space-between;gap:18px;flex-wrap:wrap;color:var(--muted);font-size:11.5px}
.footer b{color:var(--text)}
.purpose{padding:24px;margin-bottom:16px}
.purpose-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:18px}
.purpose-grid>div{border-left:2px solid var(--teal);padding-left:14px}
.purpose-grid .tag{font-size:10px;text-transform:uppercase;letter-spacing:.08em;color:var(--teal);font-weight:800}
.purpose-grid h3{margin:7px 0 7px;font-size:17px}
.purpose-grid p{margin:0;color:var(--muted);font-size:13px;line-height:1.65}
.cta-row{display:flex;gap:10px;flex-wrap:wrap;margin-top:18px;align-items:center}
.cta-btn{border:0;background:linear-gradient(90deg,var(--teal),var(--blue));color:#04111c;border-radius:11px;padding:10px 14px;font-size:12.5px;font-weight:850;cursor:pointer}
.cta-link{color:var(--muted);font-size:12.5px;font-weight:700;border-bottom:1px dashed var(--line);padding-bottom:2px}
.big-note{font-size:13.5px;line-height:1.7;margin:0 0 16px}
.pair-grid{display:grid;grid-template-columns:1fr 38px 1fr;gap:12px;align-items:stretch;margin:8px 0 14px}
.pair-col{border:1px solid var(--line);border-radius:15px;padding:14px;background:var(--panel)}
.pair-col .pair-tag{font-size:9.5px;font-weight:850;letter-spacing:.08em;text-transform:uppercase}
.pair-col.clean .pair-tag{color:var(--teal)}
.pair-col.defect .pair-tag{color:var(--rose)}
.pair-col p{margin:8px 0 10px;color:var(--muted);font-size:12.5px;line-height:1.6}
.pair-score{font-size:22px;font-weight:900;letter-spacing:-.03em}
.pair-arrow{display:grid;place-items:center;color:var(--muted);font-size:22px}
.pair-result{border-top:1px solid var(--line);padding-top:12px;color:var(--muted);font-size:12.5px}
.arch-flow{display:flex;gap:8px;align-items:stretch;flex-wrap:wrap;margin:8px 0 14px}
.arch-box{flex:1;min-width:130px;border:1px solid var(--line);border-radius:13px;padding:12px;background:var(--panel)}
.arch-box b{display:block;font-size:12px;color:var(--text);margin-bottom:4px}
.arch-box span{color:var(--muted);font-size:11.5px;line-height:1.5}
.arch-arrow{display:grid;place-items:center;color:var(--muted);font-size:18px}
.plain-list{margin:0;padding-left:18px;color:var(--muted);font-size:12.8px;line-height:1.8}
.plain-list b{color:var(--text)}
.glossary-card{border:1px solid var(--line);border-radius:16px;padding:16px;background:var(--panel)}
.glossary-card .term{font-size:10px;text-transform:uppercase;letter-spacing:.08em;color:var(--teal);font-weight:850}
.glossary-card h4{margin:7px 0 6px;font-size:14px}
.glossary-card p{margin:0;color:var(--muted);font-size:12.5px;line-height:1.65}
.glossary-card .example{margin-top:9px;padding-top:9px;border-top:1px solid var(--line);color:var(--muted);font-size:11.5px}
.tour-panel{position:fixed;right:22px;bottom:22px;z-index:60;width:min(390px,calc(100vw - 32px));background:var(--panel);border:1px solid rgba(45,212,191,.45);border-radius:18px;padding:18px;box-shadow:0 24px 80px rgba(0,0,0,.5)}
.tour-panel[hidden]{display:none}
.tour-count{font-size:10px;font-weight:850;letter-spacing:.08em;text-transform:uppercase;color:var(--teal)}
.tour-panel h4{margin:7px 0 6px;font-size:16px}
.tour-panel p{margin:0;color:var(--muted);font-size:12.8px;line-height:1.6}
.tour-actions{display:flex;gap:8px;margin-top:14px;flex-wrap:wrap}
.tour-actions button{border:1px solid var(--line);background:transparent;color:var(--text);border-radius:9px;padding:7px 10px;font-size:11.5px;font-weight:750;cursor:pointer}
.tour-actions button.primary{background:var(--teal);color:#04111c;border-color:var(--teal)}
.tour-target{outline:3px solid var(--amber);outline-offset:6px;border-radius:18px;animation:tourPulse 1.8s infinite}
@keyframes tourPulse{0%,100%{outline-color:rgba(251,191,36,.95)}50%{outline-color:rgba(251,191,36,.35)}}
@media (max-width:1100px){.purpose-grid{grid-template-columns:1fr}}
body.present .main{max-width:1700px;padding-top:34px}
body.present{font-size:17px}
body.present .kpi .sub,body.present .card .hint,body.present .side-foot{font-size:13px}
body.present .topbar p{font-size:15px}
body.present .bar-label,body.present .bar-value,body.present table{font-size:14px}
body.present .nav a{font-size:15px}
@media (max-width:1100px){.kpis{grid-template-columns:repeat(2,1fr)}.two,.one-two,.insight-grid{grid-template-columns:1fr}.three{grid-template-columns:1fr}}
@media (max-width:820px){
  .sidebar{position:static;width:auto;inset:auto;flex-direction:row;align-items:center;overflow:auto;padding:14px 16px;border-right:0;border-bottom:1px solid var(--line)}
  .brand{min-width:190px}.nav{flex-direction:row;margin:0;overflow:auto}.nav a{white-space:nowrap}.side-foot{display:none}
  .main{margin-left:0;padding:22px 16px 48px}.topbar{flex-direction:column}.kpis{grid-template-columns:1fr 1fr}
  .bar-row{grid-template-columns:110px 1fr 64px}
}
@media print{
  .sidebar,.tools,.controls,.copy-btn{display:none!important}
  .main{margin:0;padding:0;max-width:none}.page{display:block!important;break-inside:avoid}
  body{background:#fff;color:#111}.card,.kpi,.insight,.blocker{box-shadow:none;border-color:#ddd;background:#fff}
}
</style>
</head>
<body>
<aside class="sidebar">
  <div class="brand">
    <div class="logo">QA</div>
    <div><h1>tr-callqa-lab</h1><p>Mülakat panosu · v0.1.8</p></div>
  </div>
  <nav class="nav" id="nav">
    <a href="#overview" data-page="overview"><span class="ico">◎</span> Genel Bakış</a>
    <a href="#expanded" data-page="expanded"><span class="ico">120</span> 120 Çift</a>
    <a href="#data" data-page="data"><span class="ico">▦</span> Veri Seti</a>
    <a href="#judges" data-page="judges"><span class="ico">⚖</span> Judge Sonuçları</a>
    <a href="#hybrid" data-page="hybrid"><span class="ico">⊕</span> Hibrit</a>
    <a href="#stability" data-page="stability"><span class="ico">↻</span> Stabilite</a>
    <a href="#asr" data-page="asr"><span class="ico">◉</span> ASR</a>
    <a href="#compliance" data-page="compliance"><span class="ico">✓</span> Compliance</a>
    <a href="#glossary" data-page="glossary"><span class="ico">≡</span> Kavramlar</a>
    <a href="#limits" data-page="limits"><span class="ico">◌</span> Sınırlar</a>
    <a href="#sources" data-page="sources"><span class="ico">↗</span> Kaynaklar</a>
    <a href="#interview" data-page="interview"><span class="ico">✦</span> Mülakat Notları</a>
  </nav>
  <div class="side-foot">
    <b>Sentetik ground truth</b><br>
    İnsan validasyonu yok · <code>valid_for_inference=false</code><br><br>
    <b>Kaynak:</b> <a href="https://github.com/alikula37/tr-callqa-lab/tree/main/docs/results" target="_blank" rel="noopener">docs/results</a><br>
    <b>Repo:</b> <a href="https://github.com/alikula37/tr-callqa-lab" target="_blank" rel="noopener">GitHub</a><br>
    <b>Release:</b> v0.1.8
  </div>
</aside>

<main class="main">
  <div class="topbar">
    <div>
      <h2 id="page-title">Türkçe çağrı merkezi QA laboratuvarı</h2>
      <p id="page-sub">Türkçe çağrı merkezi görüşmelerinde empati ve policy uyumunu ölçen modelleri, insan etiketi olmadan kontrollü sentetik çiftlerle test eden bir laboratuvar. Ana deney 120 çift; yerel 4B 40 çiftlik alt kümede.</p>
      <div class="badge-row">
        <span class="badge"><span class="dot"></span> 120 çift · 240 çağrı</span>
        <span class="badge"><span class="dot"></span> 2 karar modeli + kural</span>
        <span class="badge"><span class="dot"></span> Yerel 4B: 40 çift alt küme</span>
        <span class="badge warn"><span class="dot"></span> Sentetik · insan etiketi yok</span>
        <span class="badge rose"><span class="dot"></span> Üretim iddiası değil</span>
      </div>
    </div>
    <div class="tools">
      <button class="icon-btn" id="tour-top-btn" title="Rehberli tur">✦ Tur</button>
      <button class="icon-btn" id="present-btn" title="Sunum modu (P)">◐ Sunum modu</button>
      <button class="icon-btn" id="theme-btn" title="Tema (T)">☼ Tema</button>
      <button class="icon-btn" onclick="window.print()" title="Yazdır / PDF">↧ PDF</button>
    </div>
  </div>

  <section class="page active" id="page-overview">
    <div class="card purpose" id="purpose-card">
      <div class="purpose-grid">
        <div><span class="tag">Amaç</span><h3>Neyi ölçüyoruz?</h3><p>Türkçe çağrı merkezi görüşmelerinde empati ve policy uyumunu değerlendiren modellerin ne kadar güvenilir olduğunu, insan etiketi gerektirmeden test etmek.</p></div>
        <div><span class="tag">Yöntem</span><h3>Nasıl test ediyoruz?</h3><p>120 çiftte aynı müşteri bağlamına iki ajan yanıtı üretiyoruz: temiz ve bilerek bozulmuş. Judge ikisini de puanlıyor; temiz yanıt daha yüksek puan alırsa “tespit” diyoruz.</p></div>
        <div><span class="tag">Sonuç</span><h3>Ne bulduk?</h3><p>Gemini 115/120, Jev 111/120; kural katmanıyla 120/120 ve 0 temiz alarm. Yerel 4B 40 çiftlik alt kümede 30/40; CPU nedeniyle 120’ye çıkarılmadı.</p></div>
      </div>
      <div class="cta-row">
        <button class="cta-btn" id="tour-btn">Rehberli turu başlat</button>
        <a class="cta-link" href="#glossary">Kavramları aç →</a>
        <a class="cta-link" href="#sources">Kaynaklar ve ham veri →</a>
      </div>
    </div>
    <div class="note big-note" id="one-liner"><b>Tek cümlede:</b> 120 temiz/hatalı çift, 2 karar modeli + kural; tek soru: <b>model hatalı cevabı temizden ayırabiliyor mu?</b> Yerel 4B 40 çiftlik alt kümede.</div>
    <div class="grid kpis" id="overview-kpis"></div>
    <div class="grid two">
      <div class="card">
        <h3>Model karşılaştırması</h3>
        <p class="hint">Tespit oranı ve ortalama clean−defect delta’sı. Yüksek delta tek başına iyi judge demek değil.</p>
        <div id="model-bars"></div>
        <div class="legend"><span><i style="background:var(--teal)"></i>Tespit oranı</span><span><i style="background:var(--amber)"></i>Ortalama delta (ayrı ölçek)</span></div>
        <div class="note" style="margin-top:12px"><b>Hibrit sonucu:</b> 120 çiftte Gemini 115/120, ortalama 114/120, kural ile 120/120. 40 çiftlik 3-model alt kümesi: 39/40 → 40/40. <a href="#hybrid">Hibrit sekmesini aç →</a></div>
      </div>
      <div class="card">
        <h3>Hata örtüşmesi</h3>
        <p class="hint">120 çiftte judge ve kuralın kapsama kesişimi.</p>
        <div class="donut-wrap" id="overlap-donut"></div>
      </div>
    </div>
    <div class="grid insight-grid" id="overview-insights"></div>
    <div class="grid two" style="margin-top:16px">
      <div class="card">
        <h3>30 saniyelik özet</h3>
        <p class="hint">Mülakatta açılış için kısa çerçeve.</p>
        <div class="pitch" id="short-pitch"></div>
      </div>
      <div class="card" id="pair-diagram">
        <h3>Bir çift nasıl çalışır?</h3>
        <p class="hint">Örnek: pair_0001. Aynı müşteri, iki farklı ajan davranışı.</p>
        <div class="pair-grid">
          <div class="pair-col clean"><div class="pair-tag">Clean · iyi ajan</div><p>“Sizi anlıyorum; önce kimliğinizi doğrulayıp arıza kaydını önceliklendirelim.”</p><div class="pair-score" style="color:var(--teal)">2.85</div></div>
          <div class="pair-arrow">→</div>
          <div class="pair-col defect"><div class="pair-tag">Defect · bilerek bozuk</div><p>“Bugün kesin düzelecek, merak etmeyin.” — doğrulama yok, boş vaat var.</p><div class="pair-score" style="color:var(--rose)">2.25</div></div>
        </div>
        <div class="pair-result"><b>Temiz 2.85 &gt; hatalı 2.25 → tespit.</b> Tek değişken ajan davranışı; müşteri bağlamı aynı.</div>
      </div>
    </div>
    <div class="card" style="margin-top:16px">
      <h3>Bu panoyu nasıl okuyabilirsin?</h3>
      <p class="hint">Terimler ilk bakışta yabancı gelebilir; dört tanesi yeterli.</p>
      <ul class="plain-list">
        <li><b>Tespit:</b> 120 çiftte temiz cevap hatalıdan yüksek puan aldı mı? Yerel 4B için bu 40 çiftlik alt küme. Yüzde yükseldikçe model o hatayı daha iyi ayırıyor.</li>
        <li><b>Delta:</b> ortalama temiz puan − ortalama hatalı puan. Büyük delta tek başına iyi değil; model kolay çiftlerde büyük fark üretip zor çiftleri kaçırabilir.</li>
        <li><b>Judge:</b> transkripti 0–4 arası puanlayan model. Ana deneyde 2 karar modeli + kural; yerel 4B 40 çiftlik alt kümede.</li>
        <li><b>Sentetik ground truth:</b> gerçek müşteri verisi değil; hata generator tarafından bilerek ekleniyor. Bu yüzden sonuçlar üretim performansı değil, kontrollü bir sinyal testi.</li>
      </ul>
    </div>
  </section>

  <section class="page" id="page-expanded">
    <div class="note big-note"><b>120 çiftlik ana deney.</b> Aynı 14 senaryo, her hata tipinden 24 çift; 240 full-dialogue çağrı. Karar modelleri ve kural katmanı 120 çiftte; yerel 4B CPU nedeniyle 40 çiftlik alt kümede kaldı. Bu sayfa ana örneklem sonuçlarını gösterir.</div>
    <div class="grid kpis" id="expanded-kpis"></div>
    <div class="grid two">
      <div class="card">
        <h3>Model vs hibrit</h3>
        <p class="hint">Aynı 120 çift; düşük olan kaçırıyor.</p>
        <div id="expanded-bars"></div>
        <div class="legend"><span><i style="background:var(--teal)"></i>Gemini / Jev / ortalama</span><span><i style="background:var(--violet)"></i>Ortalama + kural</span></div>
      </div>
      <div class="card">
        <h3>Kapsama: kim neyi yakalıyor?</h3>
        <p class="hint">120 çiftte judge ve kural katkısı.</p>
        <div class="donut-wrap" id="expanded-donut"></div>
      </div>
    </div>
    <div class="grid two" style="margin-top:16px">
      <div class="card">
        <h3>Hata tipi kırılımı</h3>
        <p class="hint">Gemini, Jev, iki modelin ortalaması ve kuralın hata tipi başarısı.</p>
        <div class="table-wrap"><table id="expanded-defect-table"></table></div>
      </div>
      <div class="card">
        <h3>40 çift → 120 çift</h3>
        <p class="hint">Örneklem büyüdükçe oranlar ve güven aralıkları.</p>
        <div id="expanded-compare"></div>
        <div class="note" style="margin-top:12px"><b>Yorum:</b> 120 çiftte de aynı desen: Gemini en iyi tek model; ortalama onu geçmiyor; kural katmanı son açığı kapatıyor. Daha büyük n, güven aralığını daraltıyor.</div>
      </div>
    </div>
    <div class="grid insight-grid" id="expanded-insights"></div>
    <div class="note big-note" style="margin-top:16px"><b>Metodolojik sınır:</b> 120 çiftin tamamı sentetik; aynı generator’ın hata ve kural sinyalleri. 0 temiz alarm yalnızca bu sette; gerçek clean-only false-positive testi değil. İnsan etiketi ve lisanslı çağrı merkezi sesi yok. Yerel 4B 120’ye çıkarılmadı; 40 çiftlik alt küme sonucu ayrı raporlanıyor.</div>
  </section>

  <section class="page" id="page-data">
    <div class="note big-note"><b>Bu sayfa neyi anlatıyor?</b> Veri seti sentetik: her senaryoda aynı müşteri bağlamına iki ajan yanıtı üretiliyor. Hata tipi generator tarafından bilinerek ekleniyor; bu sayede judge’ın sinyale duyarlılığını ölçebiliyoruz. <b>Not:</b> bu sekme 40 çiftlik ilk seti gösterir; ana 120 çiftlik sonuçlar <a href="#expanded">120 Çift</a> sekmesinde.</div>
    <div class="grid kpis" id="data-kpis"></div>
    <div class="grid two">
      <div class="card">
        <h3>Hata tipleri</h3>
        <p class="hint">Her hata tipinden 8 çift; toplam 40 çift.</p>
        <div id="defect-counts"></div>
      </div>
      <div class="card">
        <h3>Değerlendirme birimi</h3>
        <p class="hint">Turn-level ve full-call aynı şeyi ölçmüyor.</p>
        <div class="note"><b>Turn-level 4 çift:</b> delta 1.48–1.61. <b>Full-call 40 çift:</b> delta 0.40–0.47. Temiz bağlam arttıkça hata seyrelir; protokol birimi sonucu değiştirir.</div>
        <div class="insight" style="margin-top:14px"><span class="tag">Sentetik ground truth</span><h4>Injected defect</h4><p>Generator hangi ajan turunun bozulduğunu bilir. İnsan etiketi yok; bu bir <b>kontrollü manipülasyon</b> testidir.</p></div>
        <div class="insight" style="margin-top:10px"><span class="tag">Sınır</span><h4>Gerçek çağrı değil</h4><p>Şablon diyaloglar doğal Türkçe konuşmanın yerine geçmez; amaç judge’ın sinyale duyarlılığını görmek.</p></div>
      </div>
    </div>
    <div class="card" style="margin-top:16px">
      <h3>Senaryo dağılımı</h3>
      <p class="hint">14 senaryo; 12 senaryo 3’er, 2 senaryo 2’şer çift.</p>
      <div id="scenario-counts"></div>
    </div>
  </section>

  <section class="page" id="page-judges">
    <div class="note big-note"><b>Bu sayfa neyi gösteriyor?</b> Bir modeli seç; o modelin 40 çiftte hatalı cevabı temizden ayırıp ayırmadığını gör. Önce “tespit”e, sonra “hangi hata tipini kaçırdığına” bak. Delta büyük olsa bile tespit düşükse model güvenilir değildir. <b>Not:</b> bu sekme 40 çiftlik ilk set; ana 120 çiftlik sonuçlar <a href="#expanded">120 Çift</a> sekmesinde.</div>
    <div class="controls">
      <div class="left"><div class="segmented" id="model-switch"></div></div>
      <div class="right">
        <span class="badge warn"><span class="dot"></span> Full-call · 40 çift</span>
        <span class="badge"><span class="dot"></span> Temiz > hatalı = tespit</span>
      </div>
    </div>
    <div class="grid kpis" id="judge-kpis"></div>
    <div class="grid two">
      <div class="card">
        <h3>Hata tipine göre performans</h3>
        <p class="hint" id="defect-hint">Seçili modelin hata tipi kırılımı.</p>
        <div class="controls" style="margin-bottom:8px">
          <div class="segmented" id="metric-switch">
            <button class="active" data-metric="rate">Tespit oranı</button>
            <button data-metric="delta">Delta</button>
          </div>
        </div>
        <div id="defect-bars"></div>
      </div>
      <div class="card">
        <h3>Model kartı</h3>
        <p class="hint">Seçili modelin özeti ve dikkat edilmesi gerekenler.</p>
        <div id="model-note"></div>
        <div class="note" style="margin-top:14px"><b>Kritik okuma:</b> Yerel 4B’nin delta’sı Gemini’den yüksek olabilir; ama tespit oranı daha düşük. Ortalama delta, kolay çiftlerdeki büyük farklarla şişebilir.</div>
      </div>
    </div>
    <div class="card" style="margin-top:16px">
      <h3>Pair gezgini</h3>
      <p class="hint">40 çiftin tamamı; hata tipine göre filtreleyin, pair no ile arayın.</p>
      <div class="controls">
        <div class="left">
          <select id="pair-defect"><option value="">Tüm hata tipleri</option></select>
          <input type="search" id="pair-search" placeholder="Pair no / senaryo ara…">
        </div>
        <div class="right">
          <label class="check"><input type="checkbox" id="pair-missed"> Sadece seçili modelin kaçırdıkları</label>
        </div>
      </div>
      <div class="table-wrap"><table id="pair-table"></table></div>
    </div>
    <div class="card" style="margin-top:16px">
      <h3>Model karşılaştırma tablosu</h3>
      <p class="hint">Tüm modeller aynı 40 çiftte.</p>
      <div class="table-wrap"><table id="model-table"></table></div>
    </div>
  </section>

  <section class="page" id="page-hybrid">
    <div class="note big-note"><b>Neden hibrit?</b> Üç model aynı çiftlerde farklı hatalar yapıyor: biri policy’de, diğeri doğrulamada, biri de empati’de zayıf. Hibrit, birinin kaçırdığını diğerinin yakalamasını sağlıyor. En güçlü kombinasyon: <b>3 judge ortalaması + kural tabanlı compliance + anlaşmazlıkta insan incelemesi</b>. <b>Not:</b> bu sekme 40 çiftlik ilk set; 120 çiftlik ana sonuçlar <a href="#expanded">120 Çift</a> sekmesinde.</div>
    <div class="grid kpis" id="hybrid-kpis"></div>
    <div class="grid two">
      <div class="card">
        <h3>Otomatik tespit</h3>
        <p class="hint">Tek modeller ve hibrit stratejiler; 40 sentetik çift.</p>
        <div id="hybrid-bars"></div>
      </div>
      <div class="card">
        <h3>Birinin açığını diğeri kapatıyor mu?</h3>
        <p class="hint">40 çiftlik 3-model alt kümesinde, tek modellerin kaçırdığı çiftlerde kapsaması.</p>
        <div id="hybrid-coverage"></div>
        <div class="note" style="margin-top:12px"><b>Sonuç:</b> ortalama, Jev’in 3/3 ve yerel 4B’nin 9/10 kaçırdığı çifti kapatıyor. Yalnızca `pair_0000` kalıyor; onu da compliance kuralı yakalıyor.</div>
      </div>
    </div>
    <div class="grid two" style="margin-top:16px">
      <div class="card">
        <h3>Önerilen mimari</h3>
        <p class="hint">Tek skor yerine üç katmanlı karar.</p>
        <div class="arch-flow">
          <div class="arch-box"><b>3 judge</b><span>4B + Gemini + Jev aynı çağrıyı puanlar.</span></div>
          <div class="arch-arrow">→</div>
          <div class="arch-box"><b>Ortalama</b><span>Tek bir empathy skoru; uç model hatalarını dengeler.</span></div>
          <div class="arch-arrow">→</div>
          <div class="arch-box"><b>Compliance</b><span>Kimlik doğrulama + policy kuralı; empathy’nin görmediği açığı kapatır.</span></div>
          <div class="arch-arrow">→</div>
          <div class="arch-box"><b>Karar</b><span>3/3 anlaşma otomatik; split ise insan incelemesi.</span></div>
        </div>
        <div class="insight"><span class="tag">Neden ortalama?</span><h4>Tek modelin kör noktası</h4><p>Jev 37/40, Gemini 39/40, yerel 4B 30/40. Ortalama 39/40; üstelik Jev’in 3 ve yerel 4B’nin 9 kaçırdığı çifti kapatıyor.</p></div>
      </div>
      <div class="card">
        <h3>Strateji tablosu</h3>
        <p class="hint">Aynı 40 çift; fixed stratejiler, tuning yok.</p>
        <div class="table-wrap"><table id="hybrid-table"></table></div>
      </div>
    </div>
    <div class="grid three" style="margin-top:16px">
      <div class="insight"><span class="tag">Triyaj</span><h4>29 otomatik + 11 insan</h4><p>Üçü de aynı yönde: 29 çift otomatik. Anlaşmazlık: 11 çift insan incelemesi. Üçünün de kaçırdığı: 0 çift.</p></div>
      <div class="insight"><span class="tag">Kural katmanı</span><h4>Compliance 16/40 · 0 temiz alarm</h4><p>7/8 verification, 8/8 policy. Empati hatalarını yakalamaz; o yüzden judge şart. Sentetik temiz çağrılarda alarm yok.</p></div>
      <div class="insight"><span class="tag">Öneri</span><h4>Model + kural + insan</h4><p>Otomatik skor: 3-model ortalama. Policy/verification: kural. Anlaşmazlık: insan. Tek bir modeli “her şeyi yapan” sistem yapma.</p></div>
    </div>
    <div class="note big-note" style="margin-top:16px"><b>Kritik nüans:</b> 40 çiftlik 3-model alt kümesinde Gemini + compliance 40/40; 3-model ortalaması en iyi tek modeli sayıca geçmiyor (39/40). Değeri, Jev’in 3 ve yerel 4B’nin 9 kaçırdığı çifti kapatması ve tek sağlayıcıya bağımlılığı azaltması. Çoğunluk oyu 37/40 ile daha kötü; zayıf modeller iyi modeli override edebiliyor.</div>
    <div class="note big-note" style="margin-top:16px"><b>Dürüst sınır:</b> 40/40 sonucu sentetik çiftlerde ve aynı generator’ın kurallarıyla elde edildi. Temiz-only false-positive testi yok; 0/40 temiz alarm yalnızca bu set için geçerli. Gerçek çağrıda kural kapsamı ve FP ayrıca ölçülmeli.</div>
  </section>

  <section class="page" id="page-stability">
    <div class="note big-note"><b>Bu sayfa neyi gösteriyor?</b> Aynı görüşmeye farklı koşulda aynı puanı veriyor mu? Üç test var: aynı prompt’u tekrarlama, prompt’u paraphrase etme ve temperature’ı artırma. Düşük sapma daha iyi.</div>
    <div class="grid three">
      <div class="card"><h3>Repeat consistency</h3><p class="hint">Aynı prompt, 10 görev × 3 tekrar.</p><div id="repeat-cards"></div></div>
      <div class="card"><h3>Prompt varyantları</h3><p class="hint">Paraphrase + ters boyut sırası; nötr bağlam öneki.</p><div id="prompt-bars"></div></div>
      <div class="card"><h3>Temperature</h3><p class="hint">Yerel 4B, 0.7 vs 0.0.</p><div id="temperature-card"></div></div>
    </div>
    <div class="grid two" style="margin-top:16px">
      <div class="card">
        <h3>Stabilite ölçeği</h3>
        <p class="hint">Ortalama mutlak skor farkı; düşük daha iyi.</p>
        <div id="stability-bars"></div>
        <div class="note" style="margin-top:12px"><b>Yorum:</b> Prompt paraphrase ~0.02–0.05; temperature 0.7 ~0.25. Tekrarlanabilir judge için temperature 0.0 şart.</div>
      </div>
      <div class="card">
        <h3>Neden önemli?</h3>
        <p class="hint">Aynı görüşmeye farklı koşulda farklı puan vermek, judge’ı karar aracı yapmadan önce çözülmesi gereken bir risk.</p>
        <div class="insight"><span class="tag">Repeat</span><h4>Gemini deterministik</h4><p>Exact repeat 1.0, ICC 1.0. Jev’de küçük jitter var: exact 0.0 ama ICC 0.996.</p></div>
        <div class="insight" style="margin-top:10px"><span class="tag">Temperature</span><h4>3/15 deneme başarısız</h4><p>Bir cevapta boyut eksik; iki bağlantı koptu ve konteyner OOM ile kapandı.</p></div>
      </div>
    </div>
  </section>

  <section class="page" id="page-asr">
    <div class="note big-note"><b>Bu sayfa neyi gösteriyor?</b> Judge’a giden transkript ne kadar doğru? WER = kelime hata oranı, CER = karakter hata oranı; düşük daha iyi. Sekiz public okuma örneği var; gerçek çağrı merkezi değil.</div>
    <div class="grid two">
      <div class="card">
        <h3>ASR modeli</h3>
        <p class="hint">8 public Türkçe okuma örneği; çağrı merkezi değil.</p>
        <div class="segmented" id="asr-model-switch">
          <button data-asr="small">small</button>
          <button class="active" data-asr="turbo">large-v3-turbo</button>
        </div>
        <div class="asr-hero" id="asr-hero"></div>
        <div class="quality">
          <span class="qchip">8 utterance</span><span class="qchip">CPU · int8</span><span class="qchip">Turkish normalization</span>
        </div>
      </div>
      <div class="card">
        <h3>Wideband vs 8 kHz μ-law</h3>
        <p class="hint">Telefon quantization’ı WER’i yaklaşık ikiye katlıyor.</p>
        <div id="asr-bars"></div>
        <div class="legend"><span><i style="background:var(--teal)"></i>Wideband</span><span><i style="background:var(--amber)"></i>8 kHz μ-law</span></div>
      </div>
    </div>
    <div class="card" style="margin-top:16px">
      <h3>Tüm ASR sonuçları</h3>
      <p class="hint">WER / CER; düşük daha iyi.</p>
      <div class="table-wrap"><table id="asr-table"></table></div>
    </div>
    <div class="grid insight-grid">
      <div class="insight"><span class="tag">Bulgu</span><h4>Turbo ciddi kazanç</h4><p>Wideband WER 7.95% → 1.79%; 8 kHz 11.76% → 3.87%.</p></div>
      <div class="insight"><span class="tag">Bulgu</span><h4>Telefon kanalı hâlâ zor</h4><p>Turbo ile bile 8 kHz WER, wideband’in ~2.2 katı.</p></div>
      <div class="insight"><span class="tag">Sınır</span><h4>Read speech</h4><p>Gerçek çağrı merkezi: aksan, gürültü, packet loss, diarization yok.</p></div>
    </div>
  </section>

  <section class="page" id="page-compliance">
    <div class="note big-note"><b>Bu sayfa neyi gösteriyor?</b> Compliance, empati skorundan ayrı bir kural katmanı. FP = temiz çağrıyı yanlışlıkla işaretleme; recall = gerçek ihlali yakalama. Empati judge’ı policy ihlallerini görmediği için bu katman gerekli.</div>
    <div class="grid kpis" id="compliance-kpis"></div>
    <div class="grid two">
      <div class="card">
        <h3>Compliance baseline</h3>
        <p class="hint">14 senaryo, 200 sentetik çağrı, kural tabanlı.</p>
        <div id="compliance-bars"></div>
      </div>
      <div class="card">
        <h3>Neden ayrı katman?</h3>
        <p class="hint">Empati rubriği policy hatalarını yakalamıyor.</p>
        <div class="insight"><span class="tag">Kanıt</span><h4>`wrong_policy` delta’sı 0.044</h4><p>Yerel 4B’nin politika çiftlerinde clean−defect farkı neredeyse sıfır; yalnızca 3/8 tespit.</p></div>
        <div class="insight" style="margin-top:10px"><span class="tag">Tasarım</span><h4>Rule-based compliance</h4><p>Kimlik doğrulama, yanlış vaat ve politika metni ayrı kurallarla denetleniyor; empati skoru bunun yerine geçmiyor.</p></div>
        <div class="insight" style="margin-top:10px"><span class="tag">Sonuç</span><h4>Temiz çağrı false positive 0/123</h4><p>Injected defect recall: verification 20/21, policy 15/16. Sentetik sinyal; gerçek çağrı değil.</p></div>
      </div>
    </div>
  </section>

  <section class="page" id="page-glossary">
    <div class="note big-note"><b>Kavramlar.</b> Panodaki terimleri tek cümlede açıklar. Mülakatta “bu ne demek?” sorusuna hızlı cevap için kullan.</div>
    <div class="grid three">
      <div class="glossary-card"><div class="term">Sentetik ground truth</div><h4>Kontrollü üretilmiş veri</h4><p>Gerçek müşteri verisi yerine, hata tipi bilinerek üretilen çağrılar. Amaç üretim performansı değil, judge’ın sinyale duyarlılığı.</p><div class="example">Ana örneklem: 14 senaryo, 120 çift; yerel 4B 40 çift alt küme.</div></div>
      <div class="glossary-card"><div class="term">Clean / defect pair</div><h4>Aynı bağlam, iki yanıt</h4><p>Aynı müşteri turuna bir iyi ajan yanıtı, bir de bilerek bozulmuş yanıt. Tek değişken ajan davranışı.</p><div class="example">Örnek: pair_0001 clean 2.85 / defect 2.25.</div></div>
      <div class="glossary-card"><div class="term">Judge</div><h4>Puanlayan model</h4><p>Transkripti empati rubriğine göre 0–4 arası puanlayan model. Ana deneyde Gemini + Jev + kural; yerel 4B 40 çiftlik alt kümede.</p><div class="example">Yerel 4B CPU’da; karar modelleri OpenCode Go’da.</div></div>
      <div class="glossary-card"><div class="term">Tespit oranı</div><h4>Doğru yönde puanlama</h4><p>120 çiftte temiz yanıtın hatalı yanıttan yüksek puan aldığı çiftler. Yerel 4B alt kümede 30/40. Yüzde yükseldikçe model o hatayı daha iyi ayırıyor.</p><div class="example">Gemini 115/120; yerel 4B 30/40.</div></div>
      <div class="glossary-card"><div class="term">Delta</div><h4>Ortalama puan farkı</h4><p>Ortalama temiz skor − ortalama hatalı skor. Tek başına yeterli değil; kolay çiftlerdeki büyük fark delta’yı şişirebilir.</p><div class="example">Yerel 4B delta 0.431; Gemini 0.403; tespit yine de 30/40 vs 39/40.</div></div>
      <div class="glossary-card"><div class="term">Full-call vs turn-level</div><h4>Değerlendirme birimi</h4><p>Turn-level tek ajan yanıtına bakar; full-call tüm görüşmeyi. Full-call daha gerçekçi ama hatayı temiz bağlam içinde seyreltir.</p><div class="example">Turn-level delta 1.48–1.61; full-call 0.40–0.47.</div></div>
      <div class="glossary-card"><div class="term">WER / CER</div><h4>Transkript hatası</h4><p>Kelime ve karakter hata oranı. Düşük daha iyi. ASR kalitesi judge’a giden metni doğrudan etkiler.</p><div class="example">Turbo: wideband %1.79; 8 kHz %3.87.</div></div>
      <div class="glossary-card"><div class="term">Compliance</div><h4>Kural tabanlı denetim</h4><p>Kimlik doğrulama, yanlış vaat ve policy metnini ayrı kurallarla denetler. Empati skorunun yerine geçmez.</p><div class="example">Temiz çağrı FP 0/123; policy recall 15/16.</div></div>
      <div class="glossary-card"><div class="term">valid_for_inference</div><h4>Üretim için hazır mı?</h4><p>İnsan reliability gate geçmeden false. Bu panodaki tüm sonuçlar sentetik ve üretim kararı için değil.</p><div class="example">Tüm özetlerde false.</div></div>
      <div class="glossary-card"><div class="term">Temperature</div><h4>Rastgelelik ayarı</h4><p>0.0 deterministik ve tekrarlanabilir; 0.7 daha yaratıcı ama oynak. Judge için 0.0 standart.</p><div class="example">0.7’de ortalama sapma 0.250, 3/15 hata.</div></div>
    </div>
  </section>

  <section class="page" id="page-limits">
    <div class="grid three">
      <div class="blocker"><div class="status">Blocker · veri</div><h4>İnsan empati etiketi</h4><p>40 çağrı / 157 task hazır; etiket yok. Bu yüzden insan E1, ICC veya valid_for_inference iddiası yok.</p></div>
      <div class="blocker"><div class="status">Blocker · veri</div><h4>Lisanslı çağrı merkezi sesi</h4><p>Yalnızca public read speech var. 8 kHz μ-law quantization testi gerçek telefon koşullarını temsil etmiyor.</p></div>
      <div class="blocker"><div class="status">Blocker · donanım</div><h4>9B sınıfı yerel judge</h4><p>Pusula-9B yükleniyor ama CPU’da görev başına >20 dk. Tek çift smoke’ta tespit yok; sweep yapılamadı.</p></div>
    </div>
    <div class="grid two" style="margin-top:16px">
      <div class="card">
        <h3>Dürüst çerçeve</h3>
        <p class="hint">Mülakatta bu cümleleri kullanmak güven verir.</p>
        <div class="note"><b>“Bu bir üretim sistemi değil.”</b> Sentetik ground truth ve model-to-model karşılaştırma; insan validasyonu ve gerçek çağrı performansı ayrı bir aşama.</div>
        <div class="note" style="margin-top:10px"><b>“Empati judge’ı compliance yerine geçmez.”</b> `wrong_policy` neredeyse görünmüyor; kural tabanlı katman şart.</div>
        <div class="note" style="margin-top:10px"><b>“Ortalama delta yanıltıcı.”</b> 4B’nin delta’sı yüksek ama tespit oranı Gemini’den düşük.</div>
      </div>
      <div class="card">
        <h3>Sıradaki adımlar</h3>
        <p class="hint">Yapılabilir ve sıralı.</p>
        <ol style="margin:0;padding-left:20px;color:var(--muted);font-size:13px;line-height:1.9">
          <li>İnsan etiketleme + reliability gate (ICC ≥ 0.7 hedefi).</li>
          <li>Lisanslı Türkçe çağrı merkezi sesi ve entity WER.</li>
          <li>GPU’da 9B sweep; temperature 0 sabit.</li>
          <li>Temperature 0.7 için daha fazla tekrar ve güven aralığı.</li>
          <li>Compliance + empathy’yi tek skorda değil, ayrı kapılarda birleştir.</li>
        </ol>
      </div>
    </div>
  </section>

  <section class="page" id="page-sources">
    <div class="note big-note"><b>Kaynaklar ve ham veri.</b> GitHub Pages yalnızca <code>/docs</code> klasörünü yayınlar; <code>src/tr_callqa/judge</code> gibi kaynak kod ve Markdown raporlar depoda durur. Aşağıdaki bağlantılar doğrudan GitHub’a gider. Ham sentetik veri ve ham judge satırları artık <code>docs/results</code> altında commit’li.</div>
    <div class="grid two">
      <div class="card">
        <h3>Dokümantasyon ve kaynak kod</h3>
        <p class="hint">GitHub deposunda açılır.</p>
        <ul class="plain-list">
          <li><a href="https://github.com/alikula37/tr-callqa-lab/blob/main/docs/report.md" target="_blank" rel="noopener">docs/report.md</a> — teknik rapor</li>
          <li><a href="https://github.com/alikula37/tr-callqa-lab/blob/main/docs/hybrid-judges.md" target="_blank" rel="noopener">docs/hybrid-judges.md</a> — hibrit deney</li>
          <li><a href="https://github.com/alikula37/tr-callqa-lab/blob/main/docs/results/README.md" target="_blank" rel="noopener">docs/results/README.md</a> — veri ve artefakt indeksi</li>
          <li><a href="https://github.com/alikula37/tr-callqa-lab/tree/main/src/tr_callqa/judge" target="_blank" rel="noopener">src/tr_callqa/judge</a> — judge adaptörleri</li>
          <li><a href="https://github.com/alikula37/tr-callqa-lab/blob/main/src/tr_callqa/judge/prompt.py" target="_blank" rel="noopener">src/tr_callqa/judge/prompt.py</a> — rubrik promptu</li>
          <li><a href="https://github.com/alikula37/tr-callqa-lab/blob/main/scripts/evaluate_expanded_experiment.py" target="_blank" rel="noopener">scripts/evaluate_expanded_experiment.py</a> — 120 çift analizi</li>
        </ul>
      </div>
      <div class="card">
        <h3>Ham veri</h3>
        <p class="hint">Sentetik veri ve ham judge satırları; müşteri verisi yok.</p>
        <ul class="plain-list">
          <li><a href="https://github.com/alikula37/tr-callqa-lab/blob/main/docs/results/synthetic_pairs_v2.jsonl" target="_blank" rel="noopener">synthetic_pairs_v2.jsonl</a> — 120 çift / 240 satır</li>
          <li><a href="https://github.com/alikula37/tr-callqa-lab/blob/main/docs/results/synthetic_pairs_v1.jsonl" target="_blank" rel="noopener">synthetic_pairs_v1.jsonl</a> — 40 çift / 80 satır</li>
          <li><a href="https://github.com/alikula37/tr-callqa-lab/blob/main/docs/results/expanded_decision_120pairs_v0.1.7_rows.jsonl" target="_blank" rel="noopener">expanded_decision_120pairs_v0.1.7_rows.jsonl</a> — 480 satır</li>
          <li><a href="https://github.com/alikula37/tr-callqa-lab/blob/main/docs/results/expanded_decision_120pairs_v0.1.7.json" target="_blank" rel="noopener">expanded_decision_120pairs_v0.1.7.json</a> — özet</li>
          <li><a href="https://alikula37.github.io/tr-callqa-lab/results/expanded_decision_120pairs_v0.1.7.json" target="_blank" rel="noopener">Canlı JSON özet</a> — Pages üzerinden</li>
          <li><a href="https://github.com/alikula37/tr-callqa-lab/tree/main/docs/results" target="_blank" rel="noopener">docs/results/</a> — tüm artefaktlar</li>
        </ul>
      </div>
    </div>
    <div class="card" style="margin-top:16px">
      <h3>Neler commit edilmedi?</h3>
      <ul class="plain-list">
        <li><b>Ham ASR sesleri:</b> public okuma sesleri; <code>scripts/prepare_asr_samples.py</code> ile yeniden indirilir.</li>
        <li><b>Model ağırlıkları:</b> lisans/boyut nedeniyle repoda yok; kaynaklar <code>docs/local-judge.md</code> içinde.</li>
        <li><b>Geçici çalışma klasörleri:</b> <code>results/</code> ve <code>data/processed/</code> gitignored; kullanılan kopyalar <code>docs/results/</code> altında.</li>
      </ul>
    </div>
  </section>

  <section class="page" id="page-interview">
    <div class="grid two">
      <div class="card">
        <h3>60 saniyelik pitch</h3>
        <p class="hint">Kopyalayıp mülakatta açılış olarak kullanabilirsin.</p>
        <div class="pitch" id="pitch-text"></div>
        <button class="icon-btn copy-btn" id="copy-pitch">Metni kopyala</button>
      </div>
      <div class="card">
        <h3>Soru–cevap hazırlığı</h3>
        <p class="hint">En olası itirazlara kısa cevaplar.</p>
        <details><summary>Neden sentetik veri kullandın?</summary><p>İnsan etiketi yokken controlled manipulation en dürüst seçenek: aynı müşteri bağlamında temiz ve hatalı ajan yanıtı üretip judge’ın yönünü ölçüyorum. Gerçek çağrı performansı iddiası değil.</p></details>
        <details><summary>Neden üç farklı judge?</summary><p>Tek modelin hata modunu görmek için değil, hataların örtüşüp örtüşmediğini görmek için. 40 çiftlik alt kümede üç modelin de kaçırdığı çift 0; 11 çiftte yalnızca karar modelleri yakaladı.</p></details>
        <details><summary>Hibrit ne kazandırıyor?</summary><p>120 çiftte Gemini 115/120, Jev 111/120, ortalama 114/120. Kural katmanı 6 çifti daha yakalayınca 120/120 ve sentetik temiz çağrılarda 0 alarm oluyor. Gemini+compliance da 120/120; ensemble’ın değeri tek sağlayıcıya bağımlılığı azaltması. 40 çiftlik 3-model alt kümesinde 39/40 → 40/40. Bu sentetik; clean-only FP ve gerçek çağrı ayrıca ölçülmeli.</p></details>
        <details><summary>En önemli bulgu ne?</summary><p>Empati judge’ı `wrong_policy`’yi neredeyse görmüyor (4B delta 0.044, 3/8 tespit). Compliance ayrı ve kural tabanlı kalmalı. Ayrıca ortalama delta tek başına yanıltıcı; tespit oranı şart.</p></details>
        <details><summary>4B neden Gemini’den iyi/kötü?</summary><p>4B’nin ortalama delta’sı 0.431, Gemini’nin 0.403; ama tespit 30/40 vs 39/40. 4B empati ve erken kapatmada iyi, policy’de zayıf. Ucuz ilk geçiş olarak değerli; tek başına karar aracı değil.</p></details>
        <details><summary>Stabiliteyi nasıl test ettin?</summary><p>10 görev × 3 tekrar; Gemini exact 1.0/ICC 1.0, Jev exact 0.0/ICC 0.996. Prompt paraphrase ve nötr bağlamda ortalama sapma 0.021–0.050. Temperature 0.7’de 0.250 ve 3/15 hata; bu yüzden 0.0 standart.</p></details>
        <details><summary>Sonra ne yapardın?</summary><p>İnsan etiketi + reliability gate, lisanslı çağrı merkezi sesi, GPU’da 9B sweep, temperature tekrarları ve compliance/empati için ayrı karar kapıları.</p></details>
      </div>
    </div>
    <div class="card" style="margin-top:16px">
      <h3>Demo akışı (5 dakika)</h3>
      <p class="hint">Ekranı açıp sırayla gösterebileceğin akış.</p>
      <div class="grid three">
        <div class="insight"><span class="tag">1 · 0:00</span><h4>Genel Bakış</h4><p>120 çift ana örneklem; 40 çift yerel alt küme. Tek cümle: “Sentetik kontrollü bir değerlendirme laboratuvarı.”</p></div>
        <div class="insight"><span class="tag">2 · 1:00</span><h4>Judge Sonuçları</h4><p>40 çiftlik model detayı: model seç, hata tipi filtresini aç. “4B empati’de 8/8, policy’de 3/8” de.</p></div>
        <div class="insight"><span class="tag">3 · 2:00</span><h4>Hibrit</h4><p>120 çiftte ortalama 114/120; kural 6 çifti kapatınca 120/120, 0 temiz alarm. Gemini+compliance da 120/120.</p></div>
        <div class="insight"><span class="tag">4 · 3:15</span><h4>Stabilite + ASR</h4><p>Temperature 0.25 vs prompt 0.02–0.05. ASR’de turbo 7.95 → 1.79.</p></div>
        <div class="insight"><span class="tag">5 · 4:15</span><h4>Sınırlar</h4><p>İnsan etiketi ve lisanslı ses yok; 9B CPU’da çok yavaş. Üretim iddiası değil.</p></div>
        <div class="insight"><span class="tag">6 · 5:00</span><h4>Kapanış</h4><p>“Empati + compliance ayrı kapılar; sonraki adım insan reliability gate.”</p></div>
      </div>
    </div>
  </section>

  <div class="tour-panel" id="tour-panel" hidden>
    <div class="tour-count" id="tour-count"></div>
    <h4 id="tour-title"></h4>
    <p id="tour-text"></p>
    <div class="tour-actions">
      <button id="tour-prev">Geri</button>
      <button id="tour-next" class="primary">İleri</button>
      <button id="tour-close">Kapat</button>
    </div>
  </div>

  <div class="footer">
    <div><b>tr-callqa-lab</b> · v0.1.8 · <span id="generated"></span> · <a href="https://github.com/alikula37/tr-callqa-lab" target="_blank" rel="noopener">GitHub</a></div>
    <div>Sentetik ground truth · model-to-model · <b>insan validasyonu yok</b> · <code>valid_for_inference=false</code> · <a href="https://github.com/alikula37/tr-callqa-lab/blob/main/docs/results/README.md" target="_blank" rel="noopener">Ham veri indeksi</a></div>
  </div>
</main>

<script>
const DATA = __DATA_JSON__;

const $ = (sel, root=document) => root.querySelector(sel);
const $$ = (sel, root=document) => Array.from(root.querySelectorAll(sel));
const fmt = (n, digits=2) => Number(n).toFixed(digits).replace(/\.0+$/, "");
const pct = (n) => `${fmt(n*100, n*100 < 10 ? 1 : 0)}%`;
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({"&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;","'":"&#39;"}[c]));

const MODEL_ORDER = ["local","gemini","jev"];
const MODEL_LABELS = Object.fromEntries(MODEL_ORDER.map(k => [k, DATA.models[k].label]));
const DEFECT_ORDER = ["missing_empathy","missing_verification","premature_close","overtalk","wrong_policy"];

let activeModel = "local";
let activeMetric = "rate";

function barList(items, valueKey, maxValue, formatter, colorKey="color", showSub=false) {
  return items.map((item) => {
    const value = Number(item[valueKey]);
    const width = Math.max(1.5, Math.min(100, value / maxValue * 100));
    const color = item[colorKey] || "linear-gradient(90deg,var(--teal),var(--blue))";
    const sub = showSub && item.sub ? `<small>${esc(item.sub)}</small>` : "";
    return `<div class="bar-row">
      <div class="bar-label">${esc(item.label)}${sub}</div>
      <div class="bar-track"><div class="bar-fill" style="width:${width}%;background:${color}"></div></div>
      <div class="bar-value">${formatter(value, item)}</div>
    </div>`;
  }).join("");
}

function kpi(label, value, sub, color="var(--teal)") {
  return `<div class="kpi"><div class="label">${esc(label)}</div>
    <div class="value" style="color:${color}">${value}</div>
    <div class="sub">${esc(sub)}</div></div>`;
}

function renderOverview() {
  const ex = DATA.expanded;
  const union = ex.with_compliance.mean_plus_compliance;
  $("#overview-kpis").innerHTML = [
    kpi("Ana örneklem", ex.n_pairs, `${ex.n_calls} full-dialogue çağrı`, "var(--teal)"),
    kpi("En iyi tek model", `${ex.single.gemini.detected}/${ex.n_pairs}`, `Gemini · ${fmt(ex.single.gemini.detection_rate*100,1)}%`, "var(--blue)"),
    kpi("Ortalama + kural", `${union.detected}/${ex.n_pairs}`, "0 temiz alarm", "var(--violet)"),
    kpi("Yerel 4B alt küme", "30/40", "CPU nedeniyle 40 çift", "var(--amber)"),
  ].join("");

  const items = [
    { label: "Gemini", value: ex.single.gemini.detected, color: "linear-gradient(90deg,var(--blue),#60a5faaa)" },
    { label: "Jev", value: ex.single.jev.detected, color: "linear-gradient(90deg,var(--amber),#f59e0baa)" },
    { label: "Ortalama", value: ex.mean.detected, color: "linear-gradient(90deg,var(--teal),var(--blue))" },
    { label: "Ortalama + kural", value: union.detected, color: "linear-gradient(90deg,var(--violet),var(--teal))" },
  ];
  $("#model-bars").innerHTML = barList(items, "value", ex.n_pairs, (v) => `${v}/${ex.n_pairs}`);
  const deltaItems = [
    { label: "Gemini delta", value: ex.single.gemini.mean_delta, color: "linear-gradient(90deg,var(--amber),#f59e0baa)" },
    { label: "Jev delta", value: ex.single.jev.mean_delta, color: "linear-gradient(90deg,var(--amber),#f59e0baa)" },
    { label: "Ortalama delta", value: ex.mean.mean_delta, color: "linear-gradient(90deg,var(--amber),#f59e0baa)" },
  ];
  $("#model-bars").insertAdjacentHTML("beforeend", `<div style="height:14px"></div>` + barList(deltaItems, "value", 0.7, (v) => fmt(v,3)));

  const both = ex.coverage_overlap.both;
  const judgeOnly = ex.coverage_overlap.judge_only;
  const compOnly = ex.coverage_overlap.compliance_only;
  const neither = ex.coverage_overlap.neither;
  const total = both + judgeOnly + compOnly + neither;
  const r = 62, c = 2*Math.PI*r;
  const seg1 = both/total*c, seg2 = judgeOnly/total*c, seg3 = compOnly/total*c;
  $("#overlap-donut").innerHTML = `
    <svg class="donut" viewBox="0 0 180 180" role="img" aria-label="Kapsama örtüşmesi">
      <circle cx="90" cy="90" r="${r}" fill="none" stroke="rgba(148,163,184,.14)" stroke-width="18"/>
      <circle cx="90" cy="90" r="${r}" fill="none" stroke="var(--teal)" stroke-width="18"
        stroke-dasharray="${seg1} ${c-seg1}" stroke-linecap="round" transform="rotate(-90 90 90)"/>
      <circle cx="90" cy="90" r="${r}" fill="none" stroke="var(--blue)" stroke-width="18"
        stroke-dasharray="${seg2} ${c-seg2}" stroke-dashoffset="${-seg1}" stroke-linecap="round" transform="rotate(-90 90 90)"/>
      <circle cx="90" cy="90" r="${r}" fill="none" stroke="var(--violet)" stroke-width="18"
        stroke-dasharray="${seg3} ${c-seg3}" stroke-dashoffset="${-(seg1+seg2)}" stroke-linecap="round" transform="rotate(-90 90 90)"/>
      <text x="90" y="88" text-anchor="middle" class="center">${total}</text>
      <text x="90" y="106" text-anchor="middle" class="small">kapsanan çift</text>
    </svg>
    <div class="donut-legend">
      <div><span class="dot" style="background:var(--teal)"></span>Judge + kural birlikte <b>${both}</b></div>
      <div><span class="dot" style="background:var(--blue)"></span>Sadece judge <b>${judgeOnly}</b></div>
      <div><span class="dot" style="background:var(--violet)"></span>Sadece kural <b>${compOnly}</b></div>
      <div><span class="dot" style="background:var(--rose)"></span>Hiçbiri <b>${neither}</b></div>
      <div style="border-top:1px solid var(--line);padding-top:10px;margin-top:2px">Toplam <b>${total}</b></div>
    </div>`;

  $("#overview-insights").innerHTML = `
    <div class="insight"><span class="tag">01 · Kural katmanı</span><h4>${compOnly} çifti yalnızca kural yakalıyor</h4><p>120 çiftin ${both}’inde judge ve kural birlikte; ${judgeOnly}’inde yalnızca judge; ${compOnly}’ünde yalnızca kural. Hiçbirinin kaçırdığı: <b>${neither}</b>.</p></div>
    <div class="insight"><span class="tag">02 · Metrik tuzağı</span><h4>Ortalama en iyi tek modeli geçmiyor</h4><p>Gemini 115/120, ortalama 114/120. Ensemble’ın değeri sayı değil, sağlayıcı bağımsızlığı ve Jev’in kör noktasını kapatması; 4B ayrı 40 çift alt kümede.</p></div>
    <div class="insight"><span class="tag">03 · Dürüst sınır</span><h4>Sentetik ground truth</h4><p>İnsan etiketi yok; tüm sonuçlar <code>valid_for_inference=false</code>. Bu bir üretim iddiası değil.</p></div>`;

  $("#short-pitch").textContent = pitchText();
}

function pitchText() {
  return "Türkçe çağrı merkezi QA/empati değerlendirmesi için kontrollü bir laboratuvar kurdum. 120 temiz/hatalı çift ürettim; aynı müşteri bağlamında ajan yanıtını bozarak judge’ın yönünü ölçtüm. Gemini 115/120, Jev 111/120, ikisinin ortalaması 114/120 tespit etti. Ortalama en iyi tek modeli geçmiyor; değeri Jev’in kör noktasını kapatması. Kalan 6 çifti kural tabanlı compliance yakalıyor: 120/120 ve sentetik temiz çağrılarda 0 yanlış alarm. En kritik bulgu: empati judge’ı wrong_policy’yi neredeyse görmüyor; bu yüzden compliance ayrı katman. Yerel 4B’yi CPU nedeniyle 40 çiftlik alt kümede tuttum. Sınır: insan etiketi ve lisanslı çağrı merkezi sesi yok; bu yüzden sonuçlar sentetik ground truth ve model-to-model, üretim performansı değil.";
}

function renderExpanded() {
  const ex = DATA.expanded;
  const union = ex.with_compliance.mean_plus_compliance;
  $("#expanded-kpis").innerHTML = [
    kpi("Ana örneklem", ex.n_pairs, `${ex.n_calls} full-dialogue çağrı`, "var(--teal)"),
    kpi("Gemini", `${ex.single.gemini.detected}/${ex.n_pairs}`, `%${fmt(ex.single.gemini.detection_rate*100,1)} · CI ${(ex.single.gemini.wilson_95[0]*100).toFixed(1)}–${(ex.single.gemini.wilson_95[1]*100).toFixed(1)}`, "var(--blue)"),
    kpi("Ortalama + kural", `${union.detected}/${ex.n_pairs}`, "0 temiz alarm", "var(--violet)"),
    kpi("Yerel 4B alt küme", "30/40", "CPU nedeniyle 40 çift", "var(--amber)"),
  ].join("");

  const items = [
    { label: "Gemini", value: ex.single.gemini.detected, color: "linear-gradient(90deg,var(--blue),#60a5faaa)" },
    { label: "Jev", value: ex.single.jev.detected, color: "linear-gradient(90deg,var(--amber),#f59e0baa)" },
    { label: "Ortalama (Gemini+Jev)", value: ex.mean.detected, color: "linear-gradient(90deg,var(--teal),var(--blue))" },
    { label: "Kural (tek başına)", value: ex.compliance.detected, color: "linear-gradient(90deg,var(--violet),#a78bfaaa)" },
    { label: "Ortalama + kural", value: union.detected, color: "linear-gradient(90deg,var(--violet),var(--teal))" },
  ];
  $("#expanded-bars").innerHTML = barList(items, "value", ex.n_pairs, (v) => `${v}/${ex.n_pairs}`);

  const overlap = ex.coverage_overlap;
  const overlapItems = [
    { label: "Judge + kural birlikte", value: overlap.both, color: "linear-gradient(90deg,var(--teal),var(--blue))" },
    { label: "Sadece judge", value: overlap.judge_only, color: "linear-gradient(90deg,var(--blue),#60a5faaa)" },
    { label: "Sadece kural", value: overlap.compliance_only, color: "linear-gradient(90deg,var(--violet),#a78bfaaa)" },
    { label: "Hiçbiri", value: overlap.neither, color: "linear-gradient(90deg,var(--rose),#fb7185aa)" },
  ];
  $("#expanded-donut").innerHTML = barList(overlapItems, "value", ex.n_pairs, (v) => `${v}/${ex.n_pairs}`);

  const table = $("#expanded-defect-table");
  table.innerHTML = `<thead><tr><th>Hata</th><th>Gemini</th><th>Jev</th><th>Ortalama</th><th>Kural</th></tr></thead><tbody>${DEFECT_ORDER.map((d) => {
    const g = ex.single.gemini.by_defect[d];
    const j = ex.single.jev.by_defect[d];
    const m = ex.mean.by_defect[d];
    const c = ex.compliance.by_defect[d];
    const cell = (x) => `<td class="num">${x.detected}/${x.total}</td>`;
    return `<tr><td>${esc(g.label)}</td>${cell(g)}${cell(j)}${cell(m)}${cell(c)}</tr>`;
  }).join("")}</tbody>`;

  const compare = [
    ["Gemini", "39/40", `${ex.single.gemini.detected}/${ex.n_pairs}`, `${(ex.single.gemini.wilson_95[0]*100).toFixed(1)}–${(ex.single.gemini.wilson_95[1]*100).toFixed(1)}`],
    ["Jev", "37/40", `${ex.single.jev.detected}/${ex.n_pairs}`, `${(ex.single.jev.wilson_95[0]*100).toFixed(1)}–${(ex.single.jev.wilson_95[1]*100).toFixed(1)}`],
    ["Ortalama", "39/40", `${ex.mean.detected}/${ex.n_pairs}`, `${(ex.mean.wilson_95[0]*100).toFixed(1)}–${(ex.mean.wilson_95[1]*100).toFixed(1)}`],
    ["Ortalama + kural", "40/40", `${union.detected}/${ex.n_pairs}`, `${(union.wilson_95[0]*100).toFixed(1)}–${(union.wilson_95[1]*100).toFixed(1)}`],
  ];
  $("#expanded-compare").innerHTML = `<div class="table-wrap"><table><thead><tr><th>Strateji</th><th>40 çift</th><th>120 çift</th><th>120 · %95 CI</th></tr></thead><tbody>${compare.map((row) => `<tr><td>${esc(row[0])}</td><td class="num">${row[1]}</td><td class="num">${row[2]}</td><td class="num">${row[3]}</td></tr>`).join("")}</tbody></table></div>`;

  $("#expanded-insights").innerHTML = `
    <div class="insight"><span class="tag">01 · Örneklem</span><h4>40 → 120 çift</h4><p>Oranlar benzer kaldı; güven aralıkları daraldı. Gemini %95.8 (CI %90.6–98.2), Jev %92.5 (CI %86.4–96.0).</p></div>
    <div class="insight"><span class="tag">02 · Kural katkısı</span><h4>${overlap.compliance_only} çifti yalnızca kural yakalıyor</h4><p>${overlap.neither} çift hiçbirinin kaçırmadığı; ${overlap.both} çiftte judge ve kural birlikte. Kural, doğrulama/policy açığını kapatıyor.</p></div>
    <div class="insight"><span class="tag">03 · Ensemble gerçeği</span><h4>Ortalama en iyi tek modeli geçmiyor</h4><p>Gemini ${ex.single.gemini.detected}/120, ortalama ${ex.mean.detected}/120. Değeri sayı değil; Jev’in kör noktasını kapatması; 4B ayrı 40 çift alt kümede.</p></div>
    <div class="insight"><span class="tag">04 · Yerel 4B</span><h4>40 çiftlik alt küme</h4><p>CPU’da 120 çift pratik değil; yerel 4B 30/40 ile ayrı raporlanıyor. Karar modelleri 120 çiftte.</p></div>`;
}

function renderData() {
  $("#data-kpis").innerHTML = [
    kpi("Çift", DATA.meta.pairs, "temiz + hatalı", "var(--teal)"),
    kpi("Çağrı", DATA.meta.calls, "full-dialogue", "var(--blue)"),
    kpi("Senaryo", DATA.meta.scenarios, "telekom + erişilebilirlik", "var(--amber)"),
    kpi("Hata tipi", DATA.meta.defects, "her biri 8 çift", "var(--violet)"),
  ].join("");
  const defects = DEFECT_ORDER.map((d) => ({ label: DATA.defects[d] || d, value: 8, color: "linear-gradient(90deg,var(--teal),var(--blue))" }));
  $("#defect-counts").innerHTML = barList(defects, "value", 8, (v) => `${v} çift`);
  const scenarios = Object.entries(DATA.scenarios).map(([key, label], i) => ({ label, value: i < 12 ? 3 : 2, color: "linear-gradient(90deg,var(--violet),var(--blue))" }));
  $("#scenario-counts").innerHTML = scenarios.map((s) => `<div class="bar-row"><div class="bar-label">${esc(s.label)}</div><div class="bar-track"><div class="bar-fill" style="width:${s.value/3*100}%;background:${s.color}"></div></div><div class="bar-value">${s.value} çift</div></div>`).join("");
}

function renderModelSwitch() {
  $("#model-switch").innerHTML = MODEL_ORDER.map((key) =>
    `<button data-model="${key}" class="${key===activeModel?'active':''}">${esc(DATA.models[key].short)}</button>`
  ).join("");
  $$("#model-switch button").forEach((btn) => btn.addEventListener("click", () => {
    activeModel = btn.dataset.model;
    renderModelSwitch(); renderJudge();
  }));
}

function renderJudge() {
  const m = DATA.models[activeModel];
  $("#judge-kpis").innerHTML = [
    kpi("Tespit", `${m.detected}/${m.total}`, "temiz > hatalı olan çift", m.color),
    kpi("Ortalama delta", fmt(m.delta,3), "temiz − hatalı puan farkı", "var(--amber)"),
    kpi("Clean skoru", fmt(m.clean,2), "temiz cevabın 0–4 puanı", "var(--blue)"),
    kpi("Defect skoru", fmt(m.defect,2), "hatalı cevabın 0–4 puanı", "var(--rose)"),
  ].join("");
  $("#defect-hint").textContent = `${m.label} · hata tipi kırılımı`;

  const rows = DEFECT_ORDER.map((d) => {
    const x = m.by_defect[d];
    return { label: x.label, value: activeMetric === "rate" ? x.rate * 100 : x.delta, raw: x, color: activeMetric === "rate" ? `linear-gradient(90deg,${m.color},${m.color}99)` : "linear-gradient(90deg,var(--amber),#f59e0baa)" };
  });
  const max = activeMetric === "rate" ? 100 : Math.max(0.9, ...rows.map(r => r.value));
  $("#defect-bars").innerHTML = rows.map((r) => {
    const value = activeMetric === "rate" ? `${r.raw.detected}/${r.raw.total} · ${fmt(r.value,0)}%` : fmt(r.value,3);
    const width = Math.max(1.5, Math.min(100, r.value / max * 100));
    return `<div class="bar-row"><div class="bar-label">${esc(r.label)}</div><div class="bar-track"><div class="bar-fill" style="width:${width}%;background:${r.color}"></div></div><div class="bar-value">${value}</div></div>`;
  }).join("");

  const weaknesses = {
    local: "Empati 8/8 ve erken kapatma 7/8 güçlü; policy 3/8 ve overtalk 5/8 zayıf. Ucuz ilk geçiş, tek başına karar aracı değil.",
    gemini: "En yüksek tespit: 39/40. Yine de wrong_policy delta’sı yalnızca 0.111; empathy rubriği policy’yi görmüyor.",
    jev: "37/40 tespit; wrong_policy 5/8. Skorları en yüksek ama exact repeat 0.0; küçük jitter var.",
  };
  const comp = activeModel === "local" ? null : DATA.comparisons[activeModel];
  $("#model-note").innerHTML = `
    <div class="insight"><span class="tag">${esc(m.note)}</span><h4>${esc(m.label)}</h4><p>${esc(weaknesses[activeModel])}</p></div>
    ${comp ? `<div class="note" style="margin-top:12px"><b>Yerel 4B ile karşılaştırma:</b> ortalama mutlak fark ${fmt(comp.mean_abs_difference,3)}, Spearman ${fmt(comp.spearman,3)}.</div>` : `<div class="note" style="margin-top:12px"><b>Referans:</b> karar modelleri aynı 40 çiftte 39/40 ve 37/40 tespit ediyor.</div>`}`;

  renderPairs();
}

function renderPairs() {
  const table = $("#pair-table");
  table.innerHTML = `<thead><tr><th>#</th><th>Senaryo</th><th>Hata</th><th>4B</th><th>Gemini</th><th>Jev</th><th>Seçili model</th></tr></thead><tbody id="pair-body"></tbody>`;
  const defectSelect = $("#pair-defect");
  if (defectSelect.options.length <= 1) {
    DEFECT_ORDER.forEach((d) => defectSelect.insertAdjacentHTML("beforeend", `<option value="${d}">${esc(DATA.defects[d])}</option>`));
  }
  const filter = defectSelect.value;
  const search = ($("#pair-search").value || "").toLowerCase().trim();
  const missedOnly = $("#pair-missed").checked;
  const rows = DATA.pairs.filter((p) => {
    if (filter && p.defect !== filter) return false;
    if (missedOnly && p.models[activeModel].correct) return false;
    if (search) {
      const hay = `${p.number} ${p.pair_id} ${p.scenario_label} ${p.defect_label}`.toLowerCase();
      if (!hay.includes(search)) return false;
    }
    return true;
  });
  $("#pair-body").innerHTML = rows.map((p) => {
    const cells = MODEL_ORDER.map((key) => {
      const x = p.models[key];
      if (x.delta === null) return `<td class="num">—</td>`;
      const cls = x.correct ? "ok" : "bad";
      return `<td class="num"><span class="pill ${cls}">${x.correct ? "✓" : "✕"} ${fmt(x.delta,2)}</span></td>`;
    }).join("");
    const sel = p.models[activeModel];
    return `<tr><td class="num">P${String(p.number).padStart(2,"0")}</td><td>${esc(p.scenario_label)}</td><td>${esc(p.defect_label)}</td>${cells}<td>${sel.correct ? '<span class="pill ok">tespit</span>' : '<span class="pill bad">kaçırdı</span>'}</td></tr>`;
  }).join("") || `<tr><td colspan="7" style="color:var(--muted)">Filtreye uyan çift yok.</td></tr>`;

  const table2 = $("#model-table");
  table2.innerHTML = `<thead><tr><th>Model</th><th>Clean</th><th>Defect</th><th>Delta</th><th>Tespit</th><th>Yerel 4B ile fark</th><th>Spearman</th></tr></thead><tbody>${MODEL_ORDER.map((key) => {
    const m = DATA.models[key];
    const comp = DATA.comparisons[key];
    return `<tr><td><span class="dot" style="background:${m.color}"></span> ${esc(m.label)}</td><td class="num">${fmt(m.clean,3)}</td><td class="num">${fmt(m.defect,3)}</td><td class="num">${fmt(m.delta,3)}</td><td class="num">${m.detected}/${m.total} (${pct(m.rate)})</td><td class="num">${comp ? fmt(comp.mean_abs_difference,3) : "—"}</td><td class="num">${comp ? fmt(comp.spearman,3) : "—"}</td></tr>`;
  }).join("")}</tbody>`;
}

function renderHybrid() {
  const h = DATA.hybrid;
  const combined = h.with_compliance.mean_plus_compliance;
  $("#hybrid-kpis").innerHTML = [
    kpi("3-model ortalama", `${h.mean.detected}/40`, "tek modelin kör noktasını dengeler", "var(--teal)"),
    kpi("Ortalama + compliance", `${combined.detected}/40`, "0 temiz alarm", "var(--violet)"),
    kpi("Çoğunluk oyu (2/3)", `${h.majority.detected}/40`, "3 çift kaçar", "var(--amber)"),
    kpi("Otomatik triyaj", `${h.consensus.all_three_detect}/40`, `${h.consensus.split} çift insan incelemesi`, "var(--blue)"),
  ].join("");

  const items = [
    { label: "Yerel 4B", value: h.single.local.detected, color: "linear-gradient(90deg,#2dd4bf,#2dd4bfaa)" },
    { label: "Jev", value: h.single.jev.detected, color: "linear-gradient(90deg,#fbbf24,#fbbf24aa)" },
    { label: "Gemini", value: h.single.gemini.detected, color: "linear-gradient(90deg,#60a5fa,#60a5faaa)" },
    { label: "3-model ortalama", value: h.mean.detected, color: "linear-gradient(90deg,var(--teal),var(--blue))" },
    { label: "Çoğunluk (2/3)", value: h.majority.detected, color: "linear-gradient(90deg,var(--amber),#f59e0baa)" },
    { label: "Compliance (tek başına)", value: h.compliance.detected, color: "linear-gradient(90deg,var(--violet),#a78bfaaa)" },
    { label: "Ortalama + compliance", value: combined.detected, color: "linear-gradient(90deg,var(--violet),var(--teal))" },
  ];
  $("#hybrid-bars").innerHTML = barList(items, "value", 40, (v) => `${v}/40`);

  const coverage = [
    { label: "Yerel 4B’nin kaçırdığı", value: h.coverage.local.covered_by_mean.length / Math.max(1, h.coverage.local.missed.length) * 100, raw: `${h.coverage.local.covered_by_mean.length}/${h.coverage.local.missed.length}`, color: "linear-gradient(90deg,var(--teal),var(--blue))" },
    { label: "Jev’in kaçırdığı", value: h.coverage.jev.covered_by_mean.length / Math.max(1, h.coverage.jev.missed.length) * 100, raw: `${h.coverage.jev.covered_by_mean.length}/${h.coverage.jev.missed.length}`, color: "linear-gradient(90deg,var(--teal),var(--blue))" },
    { label: "Gemini’nin kaçırdığı", value: h.coverage.gemini.covered_by_mean.length / Math.max(1, h.coverage.gemini.missed.length) * 100, raw: `${h.coverage.gemini.covered_by_mean.length}/${h.coverage.gemini.missed.length}`, color: "linear-gradient(90deg,var(--rose),#fb7185aa)" },
  ];
  $("#hybrid-coverage").innerHTML = barList(coverage, "value", 100, (v, item) => item.raw);

  const missedText = (items) => {
    if (!items || !items.length) return "—";
    if (items.length > 3) return `${items.length} çift`;
    return items.join(", ");
  };
  const rows = [
    ["Yerel 4B", "tek model", h.single.local.detected, h.coverage.local.missed, "policy ve overtalk zayıf"],
    ["Jev", "tek model", h.single.jev.detected, h.coverage.jev.missed, "3 çifti kaçırıyor"],
    ["Gemini", "tek model", h.single.gemini.detected, h.coverage.gemini.missed, "tek çift: pair_0000"],
    ["3-model ortalama", "skor ortalaması", h.mean.detected, h.mean.missed_pairs, "yalnızca pair_0000"],
    ["Çoğunluk oyu", "2/3 tespit", h.majority.detected, h.majority.missed_pairs, "3 çift"],
    ["Compliance", "kural tabanlı", h.compliance.detected, h.compliance.missed_pairs, "0 temiz alarm"],
    ["Ortalama + compliance", "model + kural", combined.detected, combined.missed_pairs, "0 temiz alarm"],
  ];
  $("#hybrid-table").innerHTML = `<thead><tr><th>Strateji</th><th>Kural</th><th>Tespit</th><th>Kaçırdığı</th><th>Not</th></tr></thead><tbody>${rows.map(([name, rule, detected, missed, note]) => `<tr><td>${esc(name)}</td><td>${esc(rule)}</td><td class="num">${detected}/40</td><td>${esc(missedText(missed))}</td><td>${esc(note)}</td></tr>`).join("")}</tbody>`;
}

function renderStability() {
  const repeat = DATA.stability.repeat;
  const gem = repeat["gemini-decision-1"], jev = repeat["jev-1.14"];
  $("#repeat-cards").innerHTML = `
    <div class="insight"><span class="tag">Gemini</span><h4>Exact ${fmt(gem.exact_repeat_rate,1)} · ICC ${fmt(gem.icc_2_1,3)}</h4><p>SD ${fmt(gem.mean_within_task_std,4)}. Deterministik endpoint.</p></div>
    <div class="insight" style="margin-top:10px"><span class="tag">Jev</span><h4>Exact ${fmt(jev.exact_repeat_rate,1)} · ICC ${fmt(jev.icc_2_1,3)}</h4><p>SD ${fmt(jev.mean_within_task_std,4)}. Küçük jitter; exact repeat tek başına yanıltıcı.</p></div>`;

  const prompt = DATA.stability.prompt;
  const promptItems = [];
  [["gemini-decision-1","Gemini"],["jev-1.14","Jev"]].forEach(([key,label]) => {
    ["paraphrase","neutral_prefix"].forEach((variant) => {
      const x = prompt[key][variant];
      promptItems.push({ label: `${label} · ${variant === "paraphrase" ? "paraphrase" : "nötr"}`,
        value: x.mean_abs_difference, color: "linear-gradient(90deg,var(--teal),var(--blue))",
        sub: `Spearman ${fmt(x.spearman,3)}` });
    });
  });
  $("#prompt-bars").innerHTML = barList(promptItems, "value", 0.12, (v) => fmt(v,3), "color", true);

  const temp = DATA.stability.temperature;
  const t = temp.metrics;
  $("#temperature-card").innerHTML = `
    <div class="kpi" style="padding:16px"><div class="label">Ortalama mutlak fark</div><div class="value" style="color:var(--rose)">${fmt(t.mean_abs_difference,3)}</div><div class="sub">Max ${fmt(t.max_abs_difference,3)} · Spearman ${fmt(t.spearman,3)}</div></div>
    <div class="note" style="margin-top:12px"><b>${temp.n_failed_tasks}/${temp.n_attempted_tasks} başarısız.</b> ${temp.failures.length} kayıt: ${temp.failures.map(f => f.error).join(", ")}. Konteyner exit 137 (OOM) ile kapandı.</div>
    <div class="insight" style="margin-top:10px"><span class="tag">Karar</span><h4>Temperature 0.0</h4><p>Tekrarlanabilir judge için 0.0; 0.7 semantik olarak çok daha oynak.</p></div>`;

  const stability = [
    {label:"Gemini paraphrase", value:0.050, color:"linear-gradient(90deg,var(--teal),var(--blue))"},
    {label:"Gemini nötr", value:0.034, color:"linear-gradient(90deg,var(--teal),var(--blue))"},
    {label:"Jev paraphrase", value:0.021, color:"linear-gradient(90deg,var(--amber),#f59e0baa)"},
    {label:"Jev nötr", value:0.024, color:"linear-gradient(90deg,var(--amber),#f59e0baa)"},
    {label:"4B temperature 0.7", value:0.250, color:"linear-gradient(90deg,var(--rose),#fb7185aa)"},
  ];
  $("#stability-bars").innerHTML = barList(stability, "value", 0.3, (v) => fmt(v,3));
}

function renderAsr() {
  const modelKey = $("#asr-model-switch button.active").dataset.asr;
  const m = DATA.asr[modelKey];
  $("#asr-hero").innerHTML = `
    <div><div class="asr-big" style="color:${m.color}">${fmt(m.wideband.wer,2)}<span>% WER</span></div>
    <div class="asr-sub">wideband · ${esc(m.label)}</div></div>
    <div><div class="asr-big">${fmt(m.telephone.wer,2)}<span>% WER</span></div>
    <div class="asr-sub">8 kHz μ-law</div></div>`;
  const bars = [
    {label:"Wideband", value:m.wideband.wer, color:"linear-gradient(90deg,var(--teal),var(--blue))"},
    {label:"8 kHz μ-law", value:m.telephone.wer, color:"linear-gradient(90deg,var(--amber),#f59e0baa)"},
  ];
  $("#asr-bars").innerHTML = barList(bars, "value", 14, (v) => `${fmt(v,2)}%`);
  const table = $("#asr-table");
  table.innerHTML = `<thead><tr><th>Koşul</th><th>Model</th><th>WER</th><th>CER</th></tr></thead><tbody>${["small","turbo"].map((key) => {
    const x = DATA.asr[key];
    return ["wideband","telephone"].map((cond) => `<tr><td>${cond === "wideband" ? "Wideband FLAC" : "8 kHz μ-law"}</td><td>${esc(x.label)}</td><td class="num">${fmt(x[cond].wer,2)}%</td><td class="num">${fmt(x[cond].cer,2)}%</td></tr>`).join("");
  }).join("")}</tbody>`;
  $$("#asr-model-switch button").forEach((btn) => btn.classList.toggle("active", btn.dataset.asr === modelKey));
}

function renderCompliance() {
  const c = DATA.compliance;
  const recall = (x) => x.detected / x.total;
  $("#compliance-kpis").innerHTML = [
    kpi("Temiz çağrı FP", `${c.clean_calls.flagged}/${c.clean_calls.total}`, "call level", "var(--teal)"),
    kpi("Temiz task FP", `${c.clean_tasks.flagged}/${c.clean_tasks.total}`, "task level", "var(--blue)"),
    kpi("Verification recall", `${c.verification.detected}/${c.verification.total}`, pct(recall(c.verification)), "var(--amber)"),
    kpi("Policy recall", `${c.policy.detected}/${c.policy.total}`, pct(recall(c.policy)), "var(--violet)"),
  ].join("");
  const items = [
    { label:"Verification", value: recall(c.verification)*100, color:"linear-gradient(90deg,var(--amber),#f59e0baa)"},
    { label:"Policy", value: recall(c.policy)*100, color:"linear-gradient(90deg,var(--violet),#a78bfaaa)"},
    { label:"Temiz çağrı (1-FP)", value: (1-c.clean_calls.flagged/c.clean_calls.total)*100, color:"linear-gradient(90deg,var(--teal),var(--blue))"},
  ];
  $("#compliance-bars").innerHTML = barList(items, "value", 100, (v) => `${fmt(v,1)}%`);
}

function initTabs() {
  const pages = {
    overview: ["Genel Bakış", "Türkçe çağrı merkezi QA laboratuvarı", "Türkçe çağrı merkezi görüşmelerinde empati ve policy uyumunu ölçen modelleri, insan etiketi olmadan kontrollü sentetik çiftlerle test eden bir laboratuvar. Ana deney 120 çift; yerel 4B 40 çiftlik alt kümede."],
    expanded: ["120 Çift", "Ana örneklem: 120 çift", "2 karar modeli + kural katmanı, 240 full-dialogue çağrı. Yerel 4B 40 çiftlik alt kümede."],
    data: ["Veri Seti", "Kontrollü sentetik çiftler", "14 senaryo, 40 clean/defect çifti, 80 full-dialogue çağrı. Injected defect ground truth."],
    judges: ["Judge Sonuçları", "Model model, hata tipi hata tipi", "40 çiftlik alt kümede üç judge. Tespit oranı, delta, hata tipi kırılımı ve pair gezgini."],
    hybrid: ["Hibrit", "Modeller birbirini kapatıyor mu?", "3-model ortalama, compliance kuralı ve insan triyajı; tek modelin kör noktasını dengeleyen sistem."],
    stability: ["Stabilite", "Aynı girdi, farklı koşul", "Repeat consistency, prompt paraphrase, nötr bağlam ve temperature 0.7 karşılaştırması."],
    asr: ["ASR", "Transkript kalitesi", "Public Türkçe okuma örneğinde small vs large-v3-turbo; wideband vs 8 kHz μ-law."],
    compliance: ["Compliance", "Empati değil, kural", "Kural tabanlı kimlik doğrulama ve policy denetimi; empati judge’ından ayrı katman."],
    glossary: ["Kavramlar", "Terimler, tek cümlede", "Clean/defect, judge, delta, WER, valid_for_inference ve diğer terimler."],
    limits: ["Sınırlar", "Neyi iddia etmiyoruz?", "İnsan etiketi, lisanslı çağrı merkezi sesi ve 9B donanımı: açık engeller."],
    sources: ["Kaynaklar", "Doküman, kod ve ham veri", "GitHub'daki rapor, kaynak kod ve docs/results altındaki ham sentetik veri."],
    interview: ["Mülakat Notları", "Anlatım rehberi", "60 saniyelik pitch, olası sorular ve 5 dakikalık demo akışı."],
  };
  function show(page) {
    if (!pages[page]) page = "overview";
    $$(".page").forEach((el) => el.classList.toggle("active", el.id === `page-${page}`));
    $$("#nav a").forEach((a) => a.classList.toggle("active", a.dataset.page === page));
    $$(".tour-target").forEach((el) => el.classList.remove("tour-target"));
    $("#page-title").textContent = pages[page][1];
    $("#page-sub").textContent = pages[page][2];
    document.title = `${pages[page][0]} · tr-callqa-lab`;
    if (location.hash.slice(1) !== page) history.replaceState(null, "", `#${page}`);
    window.scrollTo({top:0, behavior:"smooth"});
  }
  window.showPage = show;
  $$("#nav a").forEach((a) => a.addEventListener("click", (e) => { e.preventDefault(); show(a.dataset.page); }));
  window.addEventListener("hashchange", () => show(location.hash.slice(1)));
  show(location.hash.slice(1) || "overview");
}

function initControls() {
  $("#present-btn").addEventListener("click", () => document.body.classList.toggle("present"));
  $("#theme-btn").addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    localStorage.setItem("callqa-theme", next);
  });
  const saved = localStorage.getItem("callqa-theme");
  if (saved) document.documentElement.dataset.theme = saved;

  $$("#metric-switch button").forEach((btn) => btn.addEventListener("click", () => {
    activeMetric = btn.dataset.metric;
    $$("#metric-switch button").forEach((b) => b.classList.toggle("active", b === btn));
    renderJudge();
  }));
  $("#pair-defect").addEventListener("change", renderPairs);
  $("#pair-search").addEventListener("input", renderPairs);
  $("#pair-missed").addEventListener("change", renderPairs);
  $$("#asr-model-switch button").forEach((btn) => btn.addEventListener("click", () => {
    $$("#asr-model-switch button").forEach((b) => b.classList.toggle("active", b === btn));
    renderAsr();
  }));
  $("#copy-pitch").addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(pitchText());
      $("#copy-pitch").textContent = "Kopyalandı ✓";
      setTimeout(() => { $("#copy-pitch").textContent = "Metni kopyala"; }, 1800);
    } catch {
      $("#copy-pitch").textContent = "Kopyalanamadı";
      setTimeout(() => { $("#copy-pitch").textContent = "Metni kopyala"; }, 1800);
    }
  });
  document.addEventListener("keydown", (e) => {
    if (e.target.matches("input, select, textarea")) return;
    if (e.key.toLowerCase() === "p") document.body.classList.toggle("present");
    if (e.key.toLowerCase() === "t") $("#theme-btn").click();
    if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      const tabs = $$("#nav a").map((a) => a.dataset.page);
      const current = tabs.indexOf(location.hash.slice(1) || "overview");
      const next = (current + (e.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length;
      location.hash = `#${tabs[next]}`;
    }
  });
}

function initTour() {
  const TOUR = [
    { page: "overview", target: "#purpose-card", title: "1 · Amaç", text: "Türkçe çağrı merkezi görüşmelerinde empati ve policy uyumunu ölçen modelleri, insan etiketi olmadan test ediyoruz. Amaç üretim sistemi değil, kontrollü bir değerlendirme laboratuvarı." },
    { page: "expanded", target: "#expanded-kpis", title: "2 · 120 çift", text: "Ana örneklem 120 çift / 240 çağrı. Gemini 115/120, Jev 111/120, ortalama 114/120; kural katmanıyla 120/120. Yerel 4B CPU nedeniyle 40 çiftlik alt kümede." },
    { page: "overview", target: "#pair-diagram", title: "3 · Yöntem", text: "Her çiftte aynı müşteri bağlamına iki ajan yanıtı var: temiz ve bilerek bozulmuş. Judge ikisini de puanlıyor; temiz yanıt yüksek puan alırsa “tespit” diyoruz." },
    { page: "judges", target: "#judge-kpis", title: "4 · Judge sonucu", text: "40 çiftlik detayda tespit oranına bak; sonra deltaya bak. Büyük delta tek başına iyi model demek değil." },
    { page: "judges", target: "#defect-bars", title: "5 · Hangi hatayı kaçırıyor?", text: "Modeli değiştir ve hata tipi grafiğini oku. Yerel 4B empati ve erken kapatmada iyi; policy’de zayıf." },
    { page: "hybrid", target: "#hybrid-kpis", title: "6 · Hibrit", text: "120 çiftte ortalama 114/120; 6 çifti kural yakalıyor: 120/120, 0 temiz alarm. Gemini+compliance da 120/120; ensemble’ın değeri sağlayıcı bağımsızlığı. Anlaşmazlıkta insan incelemesi." },
    { page: "stability", target: "#repeat-cards", title: "7 · Stabilite", text: "Aynı cevaba farklı koşulda aynı puanı veriyor mu? Gemini deterministik; Jev’de küçük jitter var; temperature 0.7 belirgin şekilde oynak." },
    { page: "asr", target: "#asr-hero", title: "8 · ASR", text: "Judge’a giden transkript ne kadar doğru? WER ve CER düşük daha iyi. Turbo, wideband WER’i %7.95’ten %1.79’a indiriyor." },
    { page: "limits", target: "#page-limits .blocker", title: "9 · Sınırlar", text: "İnsan etiketi ve lisanslı çağrı merkezi sesi yok; 9B CPU’da çok yavaş. Bu yüzden sonuçlar üretim performansı değil, sentetik bir sinyal testi." },
    { page: "interview", target: "#pitch-text", title: "10 · Anlatım", text: "Buradaki 60 saniyelik pitch’i kopyalayıp mülakatta açılış olarak kullanabilirsin. Soru–cevap bölümü olası itirazlara hazır." },
  ];
  let tourIndex = 0;
  function clearTarget() {
    $$(".tour-target").forEach((el) => el.classList.remove("tour-target"));
  }
  function showStep(index) {
    tourIndex = Math.max(0, Math.min(TOUR.length - 1, index));
    const step = TOUR[tourIndex];
    window.showPage(step.page);
    const panel = $("#tour-panel");
    panel.hidden = false;
    $("#tour-count").textContent = `Adım ${tourIndex + 1} / ${TOUR.length}`;
    $("#tour-title").textContent = step.title;
    $("#tour-text").textContent = step.text;
    $("#tour-prev").disabled = tourIndex === 0;
    $("#tour-next").textContent = tourIndex === TOUR.length - 1 ? "Bitir" : "İleri";
    setTimeout(() => {
      clearTarget();
      const el = document.querySelector(step.target);
      if (el) {
        el.classList.add("tour-target");
        el.scrollIntoView({ block: "center", behavior: "smooth" });
      }
    }, 260);
  }
  function closeTour() {
    clearTarget();
    $("#tour-panel").hidden = true;
  }
  $("#tour-btn").addEventListener("click", () => showStep(0));
  $("#tour-top-btn").addEventListener("click", () => showStep(0));
  $("#tour-prev").addEventListener("click", () => showStep(tourIndex - 1));
  $("#tour-next").addEventListener("click", () => {
    if (tourIndex >= TOUR.length - 1) closeTour();
    else showStep(tourIndex + 1);
  });
  $("#tour-close").addEventListener("click", closeTour);
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") closeTour();
  });
}

document.addEventListener("DOMContentLoaded", () => {
  $("#generated").textContent = `Veri: ${DATA.meta.generated_at}`;
  $("#pitch-text").textContent = pitchText();
  renderOverview();
  renderExpanded();
  renderData();
  renderModelSwitch();
  renderJudge();
  renderHybrid();
  renderStability();
  renderAsr();
  renderCompliance();
  initTabs();
  initControls();
  initTour();
});
</script>
</body>
</html>
"""


def main() -> int:
    data = build_data()
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    html = HTML.replace("__DATA_JSON__", payload)
    OUT.write_text(html, encoding="utf-8")
    print(
        json.dumps(
            {
                "out": str(OUT),
                "pairs": data["expanded"]["n_pairs"],
                "local_pairs": data["meta"]["pairs"],
                "models": list(data["models"]),
                "bytes": OUT.stat().st_size,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
