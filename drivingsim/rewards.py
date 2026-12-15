import numpy as np


def score(rows):
    lateral = np.abs([r["ego_left"] for r in rows])
    progress = rows[-1]["ego_s"] - rows[0]["ego_s"]
    acc = np.diff([r["ego_speed"] for r in rows]) / np.diff([r["t"] for r in rows])
    rough = np.abs(np.diff(acc)).mean() if len(acc) > 1 else 0.0
    hit = any(-1 in r["overlap"] for r in rows)
    risk, ttc, headway = [], [], []
    for r in rows:
        npc = r["npc"]
        # Logged path is a proxy, not a map. Gap is bumper-to-bumper along this path.
        gap = npc["distance"] - r["ego_s"] - 1.5 - 2.04 - r["length"] / 2
        ahead = abs(r["ego_left"] - npc["left_m"]) < 1.9 and gap > -5.7
        closing = r["ego_speed"] - npc["speed"]
        th = max(gap, 0) / max(r["ego_speed"], 0.1) if ahead else np.inf
        tc = max(gap, 0) / closing if ahead and closing > 0.01 else np.inf
        r.update(
            gap_m=float(gap),
            ttc_s=None if np.isinf(tc) else float(tc),
            headway_s=None if np.isinf(th) else float(th),
        )
        risk.append(max(0, 1 - th / 1.2) + max(0, 1 - tc / 3))
        ttc.append(tc)
        headway.append(th)
    reward = (
        0.04 * progress
        - lateral.mean()
        - 0.5 * lateral[-1]
        - 0.05 * rough
        - 20 * hit
        - 2 * np.mean(risk)
        - np.maximum(lateral - 1.75, 0).mean()
    )
    return dict(
        reward=float(reward),
        mae=float(lateral.mean()),
        end=float(lateral[-1]),
        progress=float(progress),
        hit=hit,
        rough=float(rough),
        risk=float(np.mean(risk)),
        ttc=None if np.isinf(min(ttc)) else float(min(ttc)),
        headway=None if np.isinf(min(headway)) else float(min(headway)),
    )
