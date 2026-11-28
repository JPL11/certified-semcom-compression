import json,sys
A=json.load(open(sys.argv[1])); sec=sys.argv[2:]
V=["fp32","int8","int4","enc_scale_i4","enc_scale_bin","enc_imp_i4","bin","kd_i2","kd_T4","kd_T2","kd_T175","kd_T15","kd_T125","kd_T1","skd_T1a5","skd_T2a5","skd_T2a9","skd_T4a9"]
f3=lambda x:"%.3f"%x
def ft(v,m,c,tm):
    k=[A["fixedtier"].get(f"{v}/{m}/{c}/{tm}/r{i}") for i in range(3)]
    if k[0] is None: return "-"
    return " ".join("%.3f(%d)"%(c_["mean"],c_["n_gt"]) for c_ in k)
def rs(v,m,c,tm):
    k=[A["resample"].get(f"{v}/{m}/{c}/{tm}/r{i}") for i in range(3)]
    if k[0] is None: return "-"
    return " ".join("%.3f[%.3f,%.3f]"%(c_["mean"],c_["ci"][0],c_["ci"][1]) for c_ in k)
print("seeds",A["n_seeds"])
if "t1" in sec:
    print("variant | orig pay viol+-sd [ci] top | inc pay | recal viol pay | wit knn+-sd | err full")
    for v in V:
        o=A["loop_orig"][f"{v}/shipped/cl8_15"]; l=A["loop_lookup"][f"{v}/shipped/cl8_15/0.1"]
        r=A["loop_orig"].get(f"{v}/recal/cl8_15"); lr=A["loop_lookup"].get(f"{v}/recal/cl8_15/0.1")
        w=A["witness"].get(v)
        print("%-13s| %.3f %.3f+-%.3f [%.3f,%.3f] top %.2f | inc %.3f v %.3f | recal %s | wit %s | err %.3f"%(v,o["payload"][0],o["viol"][0],o["viol"][1],o["viol_ci"][0],o["viol_ci"][1],o["top"][0],l["payload_inc"][0],l["viol_rate"][0],("%.3f+-%.3f pay %.3f inc %.3f"%(r["viol"][0],r["viol"][1],r["payload"][0],lr["payload_inc"][0])) if r else "-",("%.2f+-%.2f"%tuple(w["knn_min3"])) if w else "-",A["fixed_full"][v]["err"][0]))
if "ft" in sec:
    for c in ("iid4_15","iid2_05"):
        for tm in ("mission","grid"):
            print("--",c,tm,"shipped | recal   (mean(nseeds>delta) per tier)")
            for v in V: print("%-13s| %s | %s"%(v,ft(v,"shipped",c,tm),ft(v,"recal",c,tm)))
if "ftd" in sec:
    for c in ("iid4_15","iid2_05"):
        for tm in ("mission","grid"):
            print("--",c,tm,"shipped: mean[ci] diff[ci] per tier")
            for v in ("fp32","int4","enc_imp_i4","bin","kd_T1","skd_T1a5"):
                for m in ("shipped","recal"):
                    k=[A["fixedtier"].get(f"{v}/{m}/{c}/{tm}/r{i}") for i in range(3)]
                    if k[0] is None: continue
                    print("%-11s %-7s| "%(v,m)+" | ".join("%.3f[%.3f,%.3f] d%+.3f[%+.3f,%+.3f] %d/%d"%(x["mean"],*x["ci"],x["diff"],*x["diff_ci"],x["n_diff_pos"],A["n_seeds"]) for x in k))
if "rs" in sec:
    print("resample meta",A.get("resample_meta"))
    for c in ("iid4_15","iid2_05"):
        for tm in ("grid","mission"):
            print("--",c,tm,"shipped | recal  mean[seed-t CI] per tier")
            for v in V: print("%-13s| %s | %s"%(v,rs(v,"shipped",c,tm),rs(v,"recal",c,tm)))
if "rsd" in sec:
    for c in ("iid4_15","iid2_05"):
        for tm in ("grid","mission"):
            print("--",c,tm,"diff vs fp32 [ci], frac draws>delta")
            for v in ("fp32","int4","enc_imp_i4","bin","kd_T1","skd_T1a5","kd_T2"):
                for m in ("shipped","recal"):
                    k=[A["resample"].get(f"{v}/{m}/{c}/{tm}/r{i}") for i in range(3)]
                    if k[0] is None: continue
                    print("%-11s %-7s| "%(v,m)+" | ".join("d%+.3f[%+.3f,%+.3f] f>%.2f"%(x["diff"],*x["diff_ci"],x["frac_gt"]) for x in k))
if "wit" in sec:
    for v in V[1:]:
        w=A["witness"][v]
        print("%-13s knn %.2f+-%.2f (4t %.2f) mond %.2f+-%.2f ent %.2f+-%.2f ks %.2f+-%.2f accshift %+.2f+-%.2f agree %.2f+-%.2f | knn seeds %s"%(v,*w["knn_min3"],w["knn_min4"][0],*w["mond_min3"],*w["ent_min3"],*w["ks_max3"],*w["acc_shift_max3"],*w["dec_agree_min3"]," ".join("%.2f"%x for x in w["knn_min3_per_seed"][:5])))
if "loops" in sec:
    for v in ("fp32","kd_T1","bin","enc_imp_i4","kd_i2","skd_T1a5"):
        for m in ("shipped","recal"):
            for c in ("cl8_15","cl8_sv","iid4_15","iid2_sv"):
                l=A["loop_lookup"].get(f"{v}/{m}/{c}/0.1")
                if not l: continue
                o=A["loop_orig"].get(f"{v}/{m}/{c}")
                print("%-10s %-7s %-7s cum %.3f inc %.3f viol %.3f+-%.3f top %.2f err %.3f %s"%(v,m,c,l["payload_cum"][0],l["payload_inc"][0],*l["viol_rate"],l["top_rate"][0],l["err"][0],("| orig pay %.3f viol %.3f+-%.3f top %.2f"%(o["payload"][0],*o["viol"],o["top"][0])) if o else ""))
if "conf" in sec:
    for k,r in A["conf"].items():
        if k.split("/")[0] in ("fp32","kd_T1","bin","int4","kd_i2","enc_imp_i4","skd_T1a5"):
            print("%-18s tuned inc %.3f cum %.3f viol %.3f+-%.3f err %.3f | cert err %.3f inc %.3f viol %.3f ; conf@same err inc %.3f viol %.3f | taus %s"%(k,r["tuned_payload_inc"][0],r["tuned_payload_cum"][0],*r["tuned_viol"],r["tuned_err"][0],r["matched_err"],r["cert_payload_inc"],r["cert_viol"],r["matched_payload_inc"],r["matched_viol"],r["tau_tuned"][:5]))
if "mech" in sec:
    for k,r in A["mech"].items():
        print("%-22s occ %s | q85 %s | mis %s | bound %s"%(k," ".join("%.2f"%x for x in r["occ"])," ".join("%+.3f"%x for x in r["ex_q85"])," ".join("%.2f"%x for x in r["mis"])," ".join("%.3f"%x for x in r["bound_mean"])))
if "hold" in sec:
    for v in V: print("%-13s %s"%(v,A["holdout"][v]))
if "meta" in sec: print(A["meta"])
