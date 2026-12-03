"""Đọc log huấn luyện của repo (trainer.py): đường cong top-1 (CNN) và Ā. Dùng chung cho eval_modes / compare_two_runs."""
import re

_NUM = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def parse_train_log(path):
    """Trả {"curve": [...], "avg": float|None}: lấy lần xuất hiện CUỐI của 'CNN top1 curve' và 'Average Accuracy (CNN)'."""
    curve, avg = None, None
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = re.search(r"CNN top1 curve: \[(.*?)\]", line)
            if m:
                body = re.sub(r"np\.float\d+\(", "(", m.group(1))          # np.float64(12.3) -> (12.3)
                curve = [float(v) for v in _NUM.findall(body)]
            m = re.search(r"Average Accuracy \(CNN\): (\S+)", line)
            if m:
                avg = float(m.group(1))
    return {"curve": curve, "avg": avg}
