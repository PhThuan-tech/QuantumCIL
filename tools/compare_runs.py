"""Trích kết quả từ log trong tools/outs/ và so với Table 1 của paper.
Chạy:  python compare_runs.py   ->  ghi outs/cmp_parsed.json (dễ đọc) + in bảng tóm tắt.
- Mỗi file .log được nhận diện theo ĐƯỜNG DẪN:  .../<dataset>/<init|0>/<increment>/<file>.log  (0 nghĩa là init == increment),
  nên một lần chạy có thể có nhiều chia task cho cùng dataset (vd IN-A 0/10 và 0/20).
- Nếu một run có >1 log cho cùng dataset, nhãn là "<run>@B0-Inc20" (thêm "#<hậu tố tên file>" nếu cùng chia task, vd "#relu"); ngược lại nhãn là tên run.
- Lần chạy mới: đặt thư mục (có logs/) vào outs/, script tự nhận diện."""
import glob, json, os, re, statistics as st

OUTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outs")
RUNS = sorted(d for d in os.listdir(OUTS) if os.path.isdir(os.path.join(OUTS, d, "logs")))   # mọi thư mục lần chạy trong outs/
PAPER = {  # Table 1: A = trung bình qua các task, AB = sau task cuối
    "cifar224":  {"name": "CIFAR",  "setting": "B0-Inc10", "A": 94.08, "AB": 90.20},
    "cub":       {"name": "CUB",    "setting": "B0-Inc20", "A": 93.54, "AB": 90.12},
    "imageneta": {"name": "IN-A",   "setting": "B0-Inc10", "A": 65.77, "AB": 55.56},
    "imagenetr": {"name": "IN-R",   "setting": "B0-Inc20", "A": 81.79, "AB": 77.67},
    "vtab":      {"name": "VTAB",   "setting": "B0-Inc10", "A": 95.81, "AB": 92.20},
}
num = lambda s: float(re.sub(r"np\.float64\((.*?)\)", r"\1", s))


def parse_log(path):
    t = open(path, encoding="utf8", errors="ignore").read()
    curves = re.findall(r"CNN top1 curve: \[(.*?)\]", t)
    curve = [num(v) for v in curves[-1].split(",")] if curves else []
    avg = re.findall(r"Average Accuracy \(CNN\): ([\d.]+)", t)
    fg = re.findall(r"Forgetting \(CNN\): ([\d.\-]+)", t)
    return (curve, float(avg[-1]) if avg else None, float(fg[-1]) if fg else None,
            [float(x) for x in re.findall(r"Routing accuracy \(task id\): ([\d.]+)", t)],
            [float(x) for x in re.findall(r"Task correct: \[?([\d.]+)", t)])


def setting_from_path(path):
    parts = os.path.normpath(path).split(os.sep)
    inc, init = int(parts[-2]), int(parts[-3])             # .../<dataset>/<init>/<inc>/<file>
    return ("B0-Inc%d" % inc) if init in (0, inc) else ("B%d-Inc%d" % (init, inc)), parts[-4]


def collect():
    found = {}                                             # ds -> run -> setting -> record
    for run in RUNS:
        cfgs = {}
        for c in glob.glob(os.path.join(OUTS, run, "cfg_*.json")):
            j = json.load(open(c)); cfgs[j["dataset"]] = j
        for log in sorted(glob.glob(os.path.join(OUTS, run, "logs", "**", "*.log"), recursive=True)):
            setting, ds = setting_from_path(log)
            stem = os.path.splitext(os.path.basename(log))[0]            # <prefix>_<seed>_<backbone>[_<hậu tố>].log
            pre = re.sub(r"^(?:quan_adapter|qkd)_?", "", stem.split("_1993_")[0] if "_1993_" in stem else stem.split("_")[0])
            suf = re.sub(r"^.*?in21k_(?:quan_adapter|qkd)_?", "", stem)
            tag = "_".join(x for x in (pre, suf) if x)                     # vd "norelu" hoặc "relu"
            key = setting + ("#" + tag if tag else "")
            curve, avg, forget, route, tcorr = parse_log(log)
            if not curve or avg is None:
                continue                                    # log chưa chạy xong
            r = {"setting": setting, "tasks": len(curve), "A": round(avg, 2), "AB": round(curve[-1], 2),
                 "forgetting": round(forget, 2) if forget is not None else None, "top1_curve": [round(x, 2) for x in curve]}
            c = cfgs.get(ds)                                # chỉ lấy hyper-param khi cfg khớp đúng chia task của log này
            if c and setting == (("B0-Inc%d" % c["increment"]) if c["init_cls"] == c["increment"] else "B%d-Inc%d" % (c["init_cls"], c["increment"])):
                r.update(lr=c["init_lr"], batch_size=c["batch_size"], epochs=c["epochs"])
                if "adapter_relu" in c: r["adapter_relu"] = c["adapter_relu"]
            p = PAPER.get(ds)
            if p:
                r["diff_vs_paper"] = {"A": round(avg - p["A"], 2), "AB": round(curve[-1] - p["AB"], 2)}
                r["same_setting_as_paper"] = setting == p["setting"]
            if route: r["routing_acc_per_task"] = [round(x, 1) for x in route]          # chỉ có ở model qkd (định tuyến thật)
            if tcorr: r["task_of_predicted_class_acc_per_task"] = [round(x, 1) for x in tcorr]   # chỉ có ở code gốc (suy từ logit, KHÔNG phải định tuyến)
            r["setting"] = setting
            found.setdefault(ds, {}).setdefault(run, {})[key] = r
    data = {}
    for ds, byrun in found.items():
        for run, bys in byrun.items():
            for key, r in bys.items():
                data.setdefault(ds, {})[run if len(bys) == 1 else f"{run}@{key}"] = r
    return data


def pretty(obj):
    s = json.dumps(obj, indent=2, ensure_ascii=False)
    return re.sub(r"\[\s+([^\[\]{}]*?)\s+\]", lambda m: "[" + re.sub(r"\s*\n\s*", " ", m.group(1)) + "]", s)


def summarize(data, only_same_setting):
    out = {}
    for ds, labels in data.items():
        for label, r in labels.items():
            if "diff_vs_paper" in r and (r["same_setting_as_paper"] or not only_same_setting):
                out.setdefault(label.split("@")[0], []).append((abs(r["diff_vs_paper"]["A"]), abs(r["diff_vs_paper"]["AB"])))
    return {k: {"logs": len(v), "mean_abs_diff_A": round(st.mean(a for a, _ in v), 2), "mean_abs_diff_AB": round(st.mean(b for _, b in v), 2)}
            for k, v in out.items()}


def main():
    data = collect()
    out = {"_ghi_chu": ["A = accuracy trung bình qua các task, AB = accuracy sau task cuối (Table 1). diff_vs_paper = kết quả - paper (điểm %).",
                        "same_setting_as_paper=false: chia task khác paper (vd IN-A chạy 20/20 trong khi paper ghi Inc10) nên chỉ mang tính tham khảo.",
                        "summary_same_setting: chỉ tính log đúng chia task của paper; summary_all_logs: tính mọi log."],
           "paper_table1": PAPER, "runs": data,
           "summary_same_setting": summarize(data, True), "summary_all_logs": summarize(data, False)}
    path = os.path.join(OUTS, "cmp_parsed.json")
    open(path, "w", encoding="utf8").write(pretty(out) + "\n")
    print("đã ghi", path)
    for ds, p in PAPER.items():
        print(f"{p['name']:5s} paper {p['setting']} {p['A']:.2f}/{p['AB']:.2f}")
        for label, r in data.get(ds, {}).items():
            print(f"    {label:28s} {r['setting']:9s} {r['A']:6.2f}/{r['AB']:6.2f}  diff {r['diff_vs_paper']['A']:+.2f}/{r['diff_vs_paper']['AB']:+.2f}  tasks={r['tasks']}")
    print("same_setting:", out["summary_same_setting"]); print("all_logs    :", out["summary_all_logs"])


if __name__ == "__main__":
    main()
