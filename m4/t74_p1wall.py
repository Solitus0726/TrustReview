# T7.4：为 P1 期 6 个 run 重建墙钟 = 日志 mtime − provenance.created_at（两者同机同钟）
import datetime
import json
import os

BASE = os.path.expanduser("~/trustreview/proj/saves/MECCH/all_2type_paper")
LOGS = os.path.expanduser("~/trustreview/logs/p1")
PAIRS = [("2", "M0", 0), ("3", "M1", 0), ("4", "M0", 1),
         ("5", "M1", 1), ("6", "M0", 2), ("7", "M1", 2)]

print("dir\tarm\tseed\tcreated_at\tlog_mtime\twall_s\tepochs")
for d, arm, seed in PAIRS:
    prov = os.path.join(BASE, d, "provenance.json")
    lg = os.path.join(LOGS, "t13_all_2type_paper_%s_s%d.log" % (arm, seed))
    ca = json.load(open(prov))["created_at"]
    end = os.path.getmtime(lg)
    start = datetime.datetime.fromisoformat(ca).timestamp()
    ep = sum(1 for ln in open(lg, errors="ignore") if "Val_Acc" in ln)
    stamp = datetime.datetime.fromtimestamp(end).isoformat(timespec="seconds")
    print("%s\t%s\t%d\t%s\t%s\t%.1f\t%d" % (d, arm, seed, ca, stamp, end - start, ep))
