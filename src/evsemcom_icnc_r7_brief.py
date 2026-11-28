import json,sys
A=json.load(open(sys.argv[1])); R=A["resample"]
def c(v,m,con,tm): return " ".join("%.3f[%.3f,%.3f]"%(R[f"{v}/{m}/{con}/{tm}/r{i}"]["mean"],*R[f"{v}/{m}/{con}/{tm}/r{i}"]["ci"]) for i in range(3))
def d(v,m,con,tm): return " ".join("%+.3f[%+.3f,%+.3f]"%(R[f"{v}/{m}/{con}/{tm}/r{i}"]["diff"],*R[f"{v}/{m}/{con}/{tm}/r{i}"]["diff_ci"]) for i in range(3))
print(sys.argv[1],"seeds",A["n_seeds"],{k:A["meta"][k] for k in A["meta"] if k.startswith("n_")}, A.get("resample_meta"))
for con in ("iid4_15","iid2_05"):
    for tm in ("grid","mission"):
        print("--",con,tm)
        print(" fp32          ",c("fp32","shipped",con,tm))
        for v in ("kd_T1","skd_T1a5","int4","enc_scale_bin","enc_imp_i4","bin","kd_i2"):
            print(" %-9s ship "%v,c(v,"shipped",con,tm)); 
        for v in ("kd_T1","bin","kd_i2"): print(" %-9s recal"%v,c(v,"recal",con,tm))
        print(" kd_T1 diff     ",d("kd_T1","shipped",con,tm))
V=[v for v in ["int8","int4","enc_scale_i4","enc_scale_bin","enc_imp_i4","bin","kd_i2","kd_T4","kd_T2","kd_T175","kd_T15","kd_T125","kd_T1","skd_T1a5","skd_T2a5","skd_T2a9","skd_T4a9"]]
for con in ("iid4_15","iid2_05"):
    for tm in ("grid","mission"):
        x=[R[f"{v}/recal/{con}/{tm}/r{i}"]["mean"] for v in V for i in range(3)]; print("recal range",con,tm,"%.3f %.3f"%(min(x),max(x)))
for v in ("fp32","kd_T1","skd_T1a5","bin","enc_imp_i4"):
    o=A["loop_orig"][f"{v}/shipped/cl8_15"]; w=A["witness"].get(v)
    print(v,"loop viol %.3f+-%.3f pay %.3f top %.2f"%(*o["viol"],o["payload"][0],o["top"][0]), ("wit %.2f+-%.2f ks %.2f+-%.2f below0.5: %d"%(*w["knn_min3"],*w["ks_max3"],sum(x<0.5 for x in w["knn_min3_per_seed"]))) if w else "", "err %.3f"%A["fixed_full"][v]["err"][0])
for v in ("int4","enc_scale_bin","kd_T1","kd_T125","skd_T1a5"):
    w=A["witness"][v]; print(v,"knn range %.3f %.3f ks range %.2f %.2f"%(min(w["knn_min3_per_seed"]),max(w["knn_min3_per_seed"]),min(w["ks_max3_per_seed"]),max(w["ks_max3_per_seed"])))
