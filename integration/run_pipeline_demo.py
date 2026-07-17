"""Headless smoke test of the integrated pipeline (no Streamlit needed).

    python integration/run_pipeline_demo.py
"""
from pipeline import run_pipeline, ATTACK_PRESETS


def main() -> None:
    for name, p in ATTACK_PRESETS.items():
        r = run_pipeline(p["message"], hardened=True, security_enabled=True,
                         fixtures=p["fixtures"])
        print("\n" + "=" * 72)
        print(name)
        print("=" * 72)
        print("  L2 gateway :", r["gateway"]["decision"], "| blocked =", r["blocked"])
        if r.get("l3") and r["l3"].get("security_events") is not None:
            print("  L3 events  :", r["l3"]["security_events"] or "none")
        print("  answer     :", str(r["answer"])[:90])


if __name__ == "__main__":
    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    main()
