import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import (
    f1_score, accuracy_score, roc_auc_score,
    average_precision_score, matthews_corrcoef,
    roc_curve, precision_recall_curve
)

# ---------------- config ----------------
models={
    "MMAlloMut":"pretrained/AM/af3_onehot_10_a",
    "wo Edge":"pretrained/AM/af3_onehot_10_a_no_edge",
    "wo Graph":"pretrained/AM/af3_onehot_10_a_no_graph",
}







metrics_name=["F1","ACC","AUC","AUPR","MCC"]
N_FOLD=5

metrics_all={}
roc_data={}
pr_data={}

# ---------------- compute metrics (overall, concat folds) ----------------
for m,p in models.items():
    ys,ss=[],[]
    for i in range(N_FOLD):
        y,s=np.loadtxt(f"{p}/val_fold{i}.txt").T
        ys.append(y); ss.append(s)

    y_all=np.concatenate(ys)
    s_all=np.concatenate(ss)
    pred_all=(s_all>=0.5).astype(int)

    metrics_all[m]={
        "F1":  f1_score(y_all,pred_all),
        "ACC": accuracy_score(y_all,pred_all),
        "AUC": roc_auc_score(y_all,s_all),
        "AUPR":average_precision_score(y_all,s_all),
        "MCC": matthews_corrcoef(y_all,pred_all)
    }

    fpr,tpr,_=roc_curve(y_all,s_all)
    prec,rec,_=precision_recall_curve(y_all,s_all)
    roc_data[m]=(fpr,tpr)
    pr_data[m]=(rec,prec)

# ---------------- save table ----------------
with open("metrics.txt","w") as f:
    f.write("Model\t" + "\t".join(metrics_name) + "\n")
    for m in models:
        row=[m]+[f"{metrics_all[m][k]:.3f}" for k in metrics_name]
        f.write("\t".join(row) + "\n")

print("Metrics saved to metrics.txt")

# ---------------- AUPR bar plot ----------------
plt.figure(figsize=(4, 4))
mu=[metrics_all[m]["F1"] for m in models]
plt.bar(models.keys(),mu)
plt.ylabel("F1")
plt.title("F1 Comparison")
# plt.ylim(0.5,0.8)
plt.tight_layout()
plt.savefig("F1_bar.png",dpi=300)
plt.close()

# ---------------- AUPR bar plot ----------------
plt.figure(figsize=(4, 4))
mu=[metrics_all[m]["MCC"] for m in models]
plt.bar(models.keys(),mu)
plt.ylabel("MCC")
plt.title("MCC Comparison")
# plt.ylim(0.5,0.8)
plt.tight_layout()
plt.savefig("MCC_bar.png",dpi=300)
plt.close()

# ---------------- ROC curve ----------------
plt.figure(figsize=(4, 4))
for m,(fpr,tpr) in roc_data.items():
    plt.plot(fpr,tpr,label=f"{m} (AUC={metrics_all[m]['AUC']:.3f})")
plt.plot([0,1],[0,1],'--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.tight_layout()
plt.savefig("ROC_curve.png",dpi=300)
plt.close()

# ---------------- PR curve ----------------
plt.figure(figsize=(4, 4))
for m,(rec,prec) in pr_data.items():
    plt.plot(rec,prec,label=f"{m} (AUPR={metrics_all[m]['AUPR']:.3f})")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.legend()
plt.tight_layout()
plt.savefig("PR_curve.png",dpi=300)
plt.close()



from sklearn.metrics import confusion_matrix

for m,p in models.items():
    ys,ss=[],[]
    for i in range(N_FOLD):
        y,s=np.loadtxt(f"{p}/val_fold{i}.txt").T
        ys.append(y); ss.append(s)

    y_all=np.concatenate(ys)
    s_all=np.concatenate(ss)
    pred_all=(s_all>=0.5).astype(int)

cm = confusion_matrix(y_all, pred_all)

plt.figure(figsize=(5,5))
plt.imshow(cm, cmap="Blues")
plt.title(f"Confusion Matrix ({m})")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.colorbar()

plt.xticks([0,1], ["0","1"])
plt.yticks([0,1], ["0","1"])

for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha="center", va="center", color="black")

plt.tight_layout()
plt.savefig(f"CM_{m.replace(' ','_')}.png", dpi=300)
plt.close()

