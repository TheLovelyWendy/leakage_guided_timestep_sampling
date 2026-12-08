"""Write one Kubernetes Job per run for the NRP cluster into nrp/jobs/.
Code is mounted from the ConfigMap ece285-code, results go to the PVC ece285-tab under /work/ece285.
Usage: python nrp/gen_jobs.py [smoke | exp7]
  (none)  the experiment6 grid (results6)
  exp7    the supplementary experiment7 runs (results7). The ConfigMap must also hold nrp/data/g6.json.
Each exp7 job prints its result file to the log at the end, so results can be read with kubectl logs
even if the namespace is frozen and the PVC can no longer be mounted.
"""
import os, sys
MODE = sys.argv[1] if len(sys.argv) > 1 else "grid"
os.makedirs("nrp/jobs", exist_ok=True)
TPL = """apiVersion: batch/v1
kind: Job
metadata:
  name: {name}
  labels: {{app: ece285-tab}}
spec:
  backoffLimit: 3
  ttlSecondsAfterFinished: 172800
  template:
    metadata:
      labels: {{app: ece285-tab}}
    spec:
      restartPolicy: OnFailure
      containers:
      - name: main
        image: pytorch/pytorch:2.4.1-cuda12.4-cudnn9-runtime
        command: ["bash", "-c"]
        args:
        - |
          set -o pipefail
          pip install -q scikit-learn pandas scipy && mkdir -p /work/ece285/logs && cd /work/ece285 && cp /code/* . &&
          python {script} {args} 2>&1 | grep --line-buffered -v Warning | tee -a logs/{name}.txt{dump}
        resources:
          requests: {{cpu: "4", memory: 8Gi, nvidia.com/gpu: 1, ephemeral-storage: 10Gi}}
          limits: {{cpu: "4", memory: 8Gi, nvidia.com/gpu: 1, ephemeral-storage: 10Gi}}
        volumeMounts:
        - {{name: code, mountPath: /code}}
        - {{name: work, mountPath: /work}}
      volumes:
      - name: code
        configMap: {{name: ece285-code}}
      - name: work
        persistentVolumeClaim: {{claimName: ece285-tab}}
"""
jobs = []
if MODE == "smoke":
    jobs.append(("ece285-smoke", "experiment6.py", "adult 0 1000 200 full", ""))
elif MODE == "exp7":
    for ds in ("adult", "default"):
        for s in (0, 1, 2):
            dump = f" &&\n          echo RESULT_JSON_BEGIN && cat results7/{ds}_s{s}.json && echo && echo RESULT_JSON_END"
            jobs.append((f"ece285-x7-{ds}-s{s}", "experiment7.py", f"{ds} {s}", dump))
else:
    for ds in ("adult", "default"):
        for s in (0, 1, 2): jobs.append((f"ece285-{ds}-full-s{s}", "experiment6.py", f"{ds} {s} 2000 15000 full", ""))
        for s in (0, 1):
            for n, k in ((1000, 15000), (4000, 15000), (2000, 30000)):
                jobs.append((f"ece285-{ds}-n{n}-k{k}-s{s}", "experiment6.py", f"{ds} {s} {n} {k} robust", ""))
for name, script, args, dump in jobs:
    open(f"nrp/jobs/{name}.yaml", "w", newline="\n").write(TPL.format(name=name, script=script, args=args, dump=dump))
print(len(jobs), "jobs written to nrp/jobs/")
