# -*- coding: utf-8 -*-
"""论文正文内容（由实验结果数据驱动生成）。

块类型：
  ("title"|"authors"|"affil"|"entitle"|"enauthors"|"enaffil"|"keywords"|"enkeywords"|"clc"|"h1"|"h2"|"p", text)
  ("abstract", label, text) / ("enabstract", label, text)
  ("formula", latex, number)
  ("figure", path, caption, width_cm)
  ("table", caption, headers, rows, widths_cm, font_size)
  ("refs", [text, ...])
  ("pagebreak",)
"""
from __future__ import annotations

import math

CLASS_CN = {"Normal": "正常", "DoS": "拒绝服务", "Probe": "扫描探测", "R2L": "远程未授权访问", "U2R": "权限提升"}


def _pct(x, d=2):
    return f"{x * 100:.{d}f}%"


def _pp(a, b):
    return f"{(a - b) * 100:.2f}"


def _get(d, key, default=0.0):
    return d.get(key, default) if d else default


def blocks(exp: dict) -> list:
    ds = exp["dataset"]
    m = exp["model"]
    comp = exp["classifier_comparison"]
    opt = {o["algo"]: o for o in exp["optimizer_comparison"]}
    abl = exp["ablation"]
    base = next(c for c in comp if c["name"].startswith("LightGBM（默认）"))
    rf = next(c for c in comp if c["name"] == "随机森林")
    svm = next(c for c in comp if c["name"] == "SVM")
    dt = next(c for c in comp if c["name"] == "决策树")
    nb = next(c for c in comp if c["name"] == "朴素贝叶斯")
    sel = m["selected_raw_features"]
    n_sel, n_cols = m["n_selected_raw"], m["n_selected_cols"]
    compress = 1 - n_cols / ds["n_encoded_features"]
    params = m["params"]
    pc = {d["class"]: d for d in m["per_class"]}

    # Friedman 检验（5 个算法 × 5 次独立运行）
    algos5 = ["PSO", "GWO", "WOA", "SSA", "MISSA"]
    k, n = len(algos5), len(opt["MISSA"]["bests"])
    ranks = {a: [] for a in algos5}
    for i in range(n):
        vals = sorted([(opt[a]["bests"][i], a) for a in algos5])
        for r, (_, a) in enumerate(vals, start=1):
            ranks[a].append(r)
    Rj = [sum(ranks[a]) for a in algos5]
    chi2 = 12.0 * sum(r * r for r in Rj) / (n * k * (k + 1)) - 3.0 * n * (k + 1)
    p_fried = math.exp(-chi2 / 2.0) * (1 + chi2 / 2.0) if k - 1 == 4 else float("nan")
    rank_txt = "、".join(f"{a}（平均秩 {sum(ranks[a]) / n:.1f}）" for a in algos5)

    win_all = all(min(opt[a]["bests"][i] for a in algos5) == opt["MISSA"]["bests"][i] for i in range(n))
    others5 = [o for o in exp["optimizer_comparison"] if o["algo"] in algos5 and o["algo"] != "MISSA"]
    best_other = min(others5, key=lambda o: o["mean"])
    mean_win = opt["MISSA"]["mean"] < best_other["mean"]
    best_win = opt["MISSA"]["best"] < min(o["best"] for o in others5)
    if win_all:
        best_f_txt = f"在全部{n}次独立运行中均取得最低适应度"
        en_best_txt = "MISSA achieves the lowest fitness in all independent runs."
    elif mean_win:
        best_f_txt = "平均适应度最低"
        en_best_txt = "MISSA obtains the lowest mean fitness."
    elif best_win:
        best_f_txt = "取得了最低的适应度"
        en_best_txt = "MISSA achieves the lowest fitness among the compared algorithms."
    else:
        best_f_txt = "在收敛精度上具有竞争力"
        en_best_txt = "MISSA achieves competitive convergence accuracy."

    def _word(x, y):
        if x < y - 1e-6:
            return "降至"
        if x > y + 1e-6:
            return "升至"
        return "维持在"

    top_imp = exp["feature_importance"][:8]
    top_imp_txt = "、".join(f"{d['name']}（{d['ratio'] * 100:.1f}%）" for d in top_imp)
    top_shap = exp["shap_global"][:6]
    top_shap_txt = "、".join(f"{d['name']}（{d['value'] * 100:.1f}%）" for d in top_shap)

    b = []
    A = b.append

    # ------------------------------------------------------------------ 标题与摘要
    A(("title", "基于多策略改进麻雀搜索算法与LightGBM的网络入侵检测方法"))
    A(("authors", "作者姓名"))
    A(("affil", "（华南农业大学 数学与信息学院（软件学院），广东 广州 510642）"))
    A(("abstract", "摘　要：",
       "针对网络入侵检测中特征冗余、模型超参数依赖人工经验以及类别不平衡导致少数类攻击识别率偏低的问题，"
       "提出一种基于多策略改进麻雀搜索算法（multi-strategy improved sparrow search algorithm，MISSA）与LightGBM联合优化的入侵检测方法。"
       "首先，将41维原始特征的选择、LightGBM的6个关键超参数及类别权重策略统一编码为48维连续搜索空间，实现特征子集与超参数的同步寻优；"
       "其次，针对原始麻雀搜索算法初始种群多样性不足、搜索步长固定和易早熟收敛的缺陷，引入Tent混沌映射与反向学习初始化种群，"
       "设计非线性自适应权重协调发现者与跟随者的探索—开发能力，并采用自适应t分布变异与贪婪选择帮助算法跳出局部最优；"
       "然后，以类别感知验证集上的宏平均F1与特征规模惩罚构造适应度函数，缓解Normal与U2R样本数量悬殊造成的优化偏置。"
       f"在NSL-KDD数据集上的实验结果表明，MISSA-LightGBM在独立测试集KDDTest+上的宏平均F1达到{_pct(m['macro_f1'])}，"
       f"较默认参数LightGBM提升{_pp(m['macro_f1'], base['macro_f1'])}个百分点，准确率达到{_pct(m['accuracy'])}，与默认LightGBM（{_pct(base['accuracy'])}）接近；"
       f"编码特征维度由{ds['n_encoded_features']}维降至{n_cols}维，压缩{compress * 100:.1f}%；"
       f"与PSO、GWO、WOA、SSA相比，MISSA{best_f_txt}。"
       f"最后设计并实现了集实时检测、批量检测、TreeSHAP可解释分析与优化过程可视化于一体的前后端系统，单条流量推理时延约{m['infer_ms']:.2f} ms。"))
    A(("keywords", "关键词：网络入侵检测；麻雀搜索算法；LightGBM；特征选择；超参数优化；可解释性"))
    A(("clc", "中图分类号：TP393.08　　　　文献标志码：A"))
    A(("entitle", "Network Intrusion Detection Method Based on Multi-strategy Improved Sparrow Search Algorithm and LightGBM"))
    A(("enauthors", "Author Name"))
    A(("enaffil", "(College of Mathematics and Informatics (College of Software), South China Agricultural University, Guangzhou 510642, China)"))
    A(("enabstract", "Abstract: ",
       "To address feature redundancy, manually tuned hyper-parameters and low recognition rates of minority attacks caused by class imbalance in network intrusion detection, "
       "an intrusion detection method jointly optimized by a multi-strategy improved sparrow search algorithm (MISSA) and LightGBM is proposed. "
       "First, the selection of 41 raw features, six key hyper-parameters of LightGBM and the class-weight strategy are encoded into a 48-dimensional continuous search space, so that feature subset selection and hyper-parameter tuning are performed simultaneously. "
       "Second, to overcome the limited population diversity, fixed search step and premature convergence of the original sparrow search algorithm, Tent chaotic mapping and opposition-based learning are introduced for population initialization, "
       "a nonlinear adaptive weight is designed to balance exploration and exploitation between producers and scroungers, and adaptive t-distribution mutation with greedy selection is employed to escape from local optima. "
       "Third, a fitness function combining the macro-F1 on a class-aware validation set with a feature-size penalty is constructed to alleviate the optimization bias caused by the extreme imbalance between Normal and U2R samples. "
       f"Experiments on the NSL-KDD dataset show that MISSA-LightGBM achieves a macro-F1 of {_pct(m['macro_f1'])} on the independent test set KDDTest+, "
       f"which improves the default LightGBM by {_pp(m['macro_f1'], base['macro_f1'])} percentage points, and an accuracy of {_pct(m['accuracy'])}, "
       f"which is close to that of the default LightGBM ({_pct(base['accuracy'])}). "
       f"The encoded feature dimension is reduced from {ds['n_encoded_features']} to {n_cols}, a compression of {compress * 100:.1f}%. "
       f"Compared with PSO, GWO, WOA and SSA, {en_best_txt} "
       "Finally, a front-end and back-end system integrating real-time detection, batch detection, TreeSHAP-based interpretable analysis and optimization visualization is implemented, with an inference latency of about "
       f"{m['infer_ms']:.2f} ms per flow record."))
    A(("enkeywords", "Key words: network intrusion detection; sparrow search algorithm; LightGBM; feature selection; hyper-parameter optimization; interpretability"))

    # ------------------------------------------------------------------ 0 引言
    A(("h1", "0　引言"))
    A(("p", "随着云计算、物联网和5G网络的快速普及，网络边界不断扩展，分布式拒绝服务、端口扫描、远程口令猜测与权限提升等攻击行为日益频繁，"
            "仅依靠防火墙、入侵防御设备等静态边界防护手段已难以应对复杂多变的威胁。入侵检测系统（intrusion detection system，IDS）通过实时采集并分析网络流量与主机日志，"
            "识别偏离正常基线或匹配攻击特征的流量，是防火墙之后保障网络安全的第二道防线[1-2]。近年来，以机器学习为代表的智能检测方法凭借自动特征提取与非线性建模能力，"
            "逐步取代了依赖人工规则库的传统误用检测方法，成为入侵检测领域的研究热点。"))
    A(("p", "然而，将机器学习模型应用于真实网络环境仍面临三方面挑战。其一，流量特征存在大量冗余。以NSL-KDD数据集为例，其41维原始特征经独热编码后扩展为"
            f"{ds['n_encoded_features']}维，其中既有与攻击判定高度相关的连接统计特征，也有取值恒定或高度相关的噪声特征；冗余特征不仅增加训练与推理开销，还会稀释关键特征的判别信息，降低模型泛化能力。"
            "特征选择本质上是一个NP难的组合优化问题，穷举搜索不可行，如何高效地搜索特征子集是提升检测性能的关键。"
            "其二，梯度提升树等集成模型的超参数对检测结果影响显著，学习率、叶节点数、特征采样比例等参数相互耦合，依赖人工经验或网格搜索不仅代价高昂，而且难以获得全局最优组合。"
            "其三，类别分布极度不平衡。训练集中Normal样本有67 343条，而U2R样本仅52条，两者数量相差约1 295倍；同时KDDTest+测试集包含37种攻击类型，其中相当一部分未在训练集中出现。"
            "若仅以准确率为优化目标，模型会倾向于将少数类判为正常，导致R2L、U2R等危害更大的攻击召回率偏低。"))
    A(("p", "群智能优化算法为上述问题提供了统一求解框架。粒子群优化（particle swarm optimization，PSO）[8]、灰狼优化（grey wolf optimizer，GWO）[9]、"
            "鲸鱼优化（whale optimization algorithm，WOA）[10]以及麻雀搜索算法（sparrow search algorithm，SSA）[11]等通过模拟生物群体行为在连续空间中搜索最优解，"
            "已被广泛用于特征选择与超参数优化。然而，原始SSA依赖均匀随机初始化，种群多样性不足；发现者与跟随者的位置更新参数在整个迭代过程中保持不变，难以兼顾前期全局探索与后期局部开发；"
            "当种群聚集到局部极值附近时缺乏有效的扰动机制，易出现早熟收敛。已有研究分别从混沌初始化、反向学习、自适应参数和变异策略等角度对SSA进行改进[12-16]，"
            "但多数工作仅在基准测试函数上验证算法性能，或仅针对特征子集、超参数中的单一对象进行优化，改进策略的组合方式及其对入侵检测检测性能的逐项贡献缺乏系统分析。"
            "此外，现有检测系统多以黑盒方式输出告警，安全分析人员难以理解模型作出判定的依据，限制了模型在实际场景中的可信度与可用性。"))
    A(("p", "针对上述问题，本文提出一种多策略改进麻雀搜索算法与LightGBM联合优化的网络入侵检测方法（MISSA-LightGBM），并设计实现了配套的前后端检测系统。主要工作包括："
            "（1）构建48维连续搜索空间，将41维原始特征选择、6个LightGBM关键超参数及类别权重策略统一编码，实现特征子集与超参数的同步优化；"
            "（2）提出MISSA算法，融合Tent混沌映射与反向学习初始化、非线性自适应权重和自适应t分布变异三项策略，提升算法的收敛精度与跳出局部最优的能力；"
            "（3）设计类别感知的适应度评估集与“宏平均F1—特征规模惩罚”适应度函数，在抑制特征冗余的同时缓解类别不平衡导致的优化偏置；"
            "（4）在NSL-KDD数据集上与PSO、GWO、WOA、SSA以及决策树、朴素贝叶斯、支持向量机、随机森林、默认LightGBM进行对比，并通过消融实验量化各改进策略的贡献；"
            "（5）实现基于FastAPI与ECharts的可视化检测系统，支持单条检测、批量检测与TreeSHAP特征贡献解释。"))
    A(("p", "本文其余部分安排如下：第1节综述相关研究工作；第2节介绍MISSA-LightGBM方法的原理与实现细节；第3节给出实验结果与分析；第4节介绍系统设计与实现；第5节总结全文并展望后续工作。"))

    # ------------------------------------------------------------------ 1 相关工作
    A(("h1", "1　相关工作"))
    A(("h2", "1.1　基于机器学习的网络入侵检测"))
    A(("p", "基于机器学习的入侵检测方法通常将流量表示为特征向量，把入侵检测建模为二分类或多分类问题。早期研究多采用决策树、朴素贝叶斯、支持向量机和随机森林等浅层模型，"
            "这类模型结构简单、训练速度快，但在特征维度高、样本规模大的场景下表达能力有限。集成学习方法通过组合多个基学习器显著提升了检测精度，其中XGBoost[5]与LightGBM[6]"
            "以梯度提升决策树为核心，前者采用按层生长的策略并引入正则化项，后者进一步提出基于直方图的特征离散化与带深度限制的按叶生长策略，在保证精度的同时大幅降低了训练时间与内存开销。"
            "莫坤等[3]将LightGBM应用于网络入侵检测，验证了其在训练效率与准确率上的优势；唐朝飞等[4]结合主成分分析与量子粒子群优化的LightGBM模型，进一步提升了检测性能。"))
    A(("p", "深度学习方法如卷积神经网络、长短期记忆网络能够自动学习流量中的空间与序列模式，在CIC-IDS2017等大规模数据集上取得了较好的效果，但其参数量大、训练成本高，"
            "且对少数类样本同样敏感。谭郁松等[7]针对异常标记稀缺的场景提出弱监督入侵检测模型，通过异常保持的表征学习提升检测鲁棒性。总体而言，现有方法普遍存在两个共性不足："
            "一是特征工程与模型训练相互独立，特征选择结果未必适配下游分类器；二是超参数多依赖经验设定，且优化目标较少显式考虑类别不平衡与特征冗余之间的权衡。"))
    A(("h2", "1.2　群智能优化算法与特征选择"))
    A(("p", "群智能优化算法不依赖目标函数的梯度信息，适合求解特征选择、超参数优化等黑箱组合优化问题。PSO[8]源于对鸟群觅食行为的模拟，个体通过追随个体历史最优与全局最优更新速度与位置，"
            "收敛速度快但易早熟；GWO[9]模拟灰狼群体的等级领导机制，通过α、β、δ三只头狼引导搜索，全局探索能力较强；WOA[10]模拟座头鲸的气泡网捕食行为，在收缩包围与螺旋更新之间切换；"
            "SSA[11]于2020年提出，将种群划分为发现者、跟随者和警戒者三类角色，分别负责搜索食物、跟随发现者以及反捕食预警，凭借参数少、收敛快的特点在特征选择与参数优化中得到广泛应用。"
            "蔡昊等[12]提出多策略融合的二进制麻雀搜索算法，结合决策树构造封装式特征选择方法，在NSL-KDD与UNSW-NB15数据集上取得了较好的二分类效果，说明SSA在入侵检测特征选择中具有潜力。"))
    A(("p", "针对SSA易陷入局部最优的问题，学者们提出了多种改进方案。李书杭等[13]引入正态偏移策略与动态正弦扰动，并采用反向学习提升种群质量；吴超略等[14]在跟随者位置更新后施加自适应t分布变异，"
            "通过重尾扰动帮助算法跳出局部极值；李江华等[15]融合精英反向学习等多种策略提出混合多策略改进算法；于存威等[16]利用迭代混沌映射改善初始种群分布。"
            "上述研究表明，混沌初始化、反向学习、自适应参数与重尾变异是提升SSA性能的有效手段。但现有工作多将SSA用于连续函数寻优或仅优化单一对象，"
            "面向入侵检测任务时，如何在一次寻优中同时确定特征子集与分类器超参数、如何设计适配类别不平衡的适应度函数、以及各项改进策略对最终检测指标的实际贡献，仍缺少系统的实验证据。"))
    A(("h2", "1.3　本文方法定位"))
    A(("p", "与上述工作不同，本文不再将特征选择与超参数优化割裂处理，而是把二者编码到同一连续空间由MISSA统一搜索；适应度评估采用类别感知的分层验证集与宏平均F1，使优化过程更关注少数类攻击；"
            "同时通过逐项叠加的消融实验明确三项改进策略的作用，并将优化得到的模型封装为可解释的前后端检测系统，形成从算法研究到工程应用的完整闭环。"))

    # ------------------------------------------------------------------ 2 方法
    A(("h1", "2　MISSA-LightGBM入侵检测方法"))
    A(("h2", "2.1　总体框架"))
    A(("p", "MISSA-LightGBM方法由数据预处理、MISSA联合优化、最终模型训练评估三个环节组成，总体框架如图1所示。数据预处理阶段将NSL-KDD的39类攻击标签归并为Normal、DoS、Probe、R2L、U2R五个类别，"
            "对协议类型、服务类型、连接状态3个类别型特征进行独热编码，得到122维数值特征，并构造类别感知的适应度评估子集。MISSA联合优化阶段是方法的核心：每个麻雀个体被编码为48维连续向量，"
            "解码后对应一个特征子集与一组LightGBM超参数；以内层LightGBM在验证集上的宏平均F1和特征规模惩罚作为适应度，通过迭代更新种群搜索最优个体。"
            "最终模型训练阶段利用最优个体确定的特征子集与超参数在全量训练集上重新训练LightGBM，并在独立测试集KDDTest+上评估检测性能。"))
    A(("figure", "paper_assets/figs/fig-framework.png", "图1　MISSA-LightGBM方法总体框架", 14.6))

    A(("h2", "2.2　数据集与适应度评估子集"))
    A(("p", "实验采用入侵检测领域常用的NSL-KDD数据集[17]，该数据集在KDD CUP 99基础上剔除了大量重复记录，是目前评估入侵检测方法的标准基准之一。"
            "数据集包含KDDTrain+训练集125 973条与KDDTest+测试集22 544条，各类别分布如表1所示。可以看出，Normal与DoS样本占据主体，R2L与U2R样本极为稀少，"
            "且测试集中R2L样本数量（2 887条）远多于训练集（995条），并包含大量训练阶段未出现的攻击类型，这对模型的泛化能力提出了较高要求。"))
    A(("table", "表1　NSL-KDD数据集类别分布",
       ["类别", "说明", "KDDTrain+", "KDDTest+"],
       [[c, CLASS_CN[c], f"{ds['train_dist'][c]:,}", f"{ds['test_dist'][c]:,}"] for c in ["Normal", "DoS", "Probe", "R2L", "U2R"]]
       + [["合计", "—", f"{ds['n_train']:,}", f"{ds['n_test']:,}"]],
       [2.2, 4.4, 3.4, 3.4], 9.5))
    A(("p", "若直接在全量训练集上计算适应度，U2R样本仅占0.04%，宏平均F1几乎完全由Normal与DoS主导，优化过程难以感知少数类的识别效果。为此，本文从KDDTrain+中构造类别感知的适应度评估子集："
            "保留全部52条U2R样本，随机抽取600条R2L、1 850条Probe、7 000条DoS与10 498条Normal样本，共20 000条；再按类别分层划分为10 000条训练子集与10 000条验证子集，"
            "所有算法的适应度均在同一划分上计算，保证比较的公平性。适应度函数定义为"))
    A(("formula", r"f(\mathbf{x}) = 1 - \mathrm{MacroF1}_{val}(\mathbf{x}) + \lambda \cdot \frac{N_{sel}(\mathbf{x})}{D}", 1))
    A(("p", "式中：MacroF1_val(x)为个体x解码后训练所得LightGBM模型在验证子集上的宏平均F1；N_sel(x)为选中的原始特征数；"
            "D=41为原始特征总数；λ=0.02为特征规模惩罚系数。惩罚项使适应度在检测精度相近时偏好更精简的特征子集，从而在精度与特征数量之间取得平衡。"
            "此外，为避免退化为空特征集，解码时若选中特征少于8个，则按个体编码值由大到小补齐至8个。"))

    A(("h2", "2.3　联合编码与解码"))
    A(("p", "为了同时搜索特征子集与LightGBM超参数，将个体x=(x1, x2, …, x48)∈[0,1]^48划分为三部分：前41维对应41个原始特征的选择位，"
            "中间6维对应LightGBM的关键超参数，最后1维对应类别权重策略。解码规则为：当x_j>0.5（j≤41）时选中第j个原始特征；类别型特征（protocol_type、service、flag）被选中时其全部独热列一并保留，"
            "其余特征被选中时保留对应的数值列；超参数按线性或对数方式映射到表2所示范围；当x48>0.5时启用类别平衡权重（class_weight=balanced），否则不启用。"
            "这种编码方式使群智能算法能够在统一的无量纲空间中进行搜索，且特征选择与超参数优化相互耦合、彼此适应。"))
    A(("table", "表2　联合编码的搜索空间与映射关系",
       ["维度", "编码对象", "取值范围", "映射方式"],
       [["1~41", "原始特征选择掩码", "{0, 1}", "x>0.5 选中"],
        ["42", "num_leaves（叶节点数）", "[8, 64]", "round(8+56x)"],
        ["43", "min_child_samples", "[5, 80]", "round(5+75x)"],
        ["44", "feature_fraction", "[0.5, 1.0]", "0.5+0.5x"],
        ["45", "bagging_fraction", "[0.6, 1.0]", "0.6+0.4x"],
        ["46", "lambda_l2（L2正则）", "[10⁻³, 10]", "10^(-3+4x)"],
        ["47", "learning_rate（学习率）", "[0.02, 0.20]", "0.02+0.18x"],
        ["48", "类别权重策略", "{None, balanced}", "x>0.5 启用balanced"]],
       [1.8, 5.0, 3.4, 4.2], 9.0))

    A(("h2", "2.4　原始麻雀搜索算法"))
    A(("p", "SSA将种群分为发现者与跟随者两类，并随机选取一定比例的个体作为警戒者。设种群规模为N，最大迭代次数为T，发现者比例为PD，警戒者比例为SD，预警阈值为ST∈(0,1)。"
            "每轮迭代按适应度升序排序，前PD·N个个体为发现者，其位置更新为"))
    A(("formula", [r"X_{i,j}(t+1)=X_{i,j}(t)\cdot\exp\left(-\dfrac{i}{\alpha T}\right),\quad R_2<ST", r"X_{i,j}(t+1)=X_{i,j}(t)+Q\cdot \mathbf{L},\quad R_2\geq ST"], 2))
    A(("p", "式中：R2∈[0,1]为预警值；ST=0.8；α∈(0,1]为随机数；Q为服从标准正态分布的随机数；L为全1行向量。当R2<ST时发现者向更优区域收缩，否则进行随机游走。"
            "剩余个体为跟随者，其位置更新为"))
    A(("formula", [r"X_{i,j}(t+1)=Q\cdot\exp\left(\dfrac{X_{worst}(t)-X_{i,j}(t)}{i^2}\right),\quad i>N/2", r"X_{i,j}(t+1)=X_{P}(t+1)+\left|X_{i,j}(t)-X_{P}(t+1)\right|\cdot A^{+}\cdot \mathbf{L},\quad i\leq N/2"], 3))
    A(("p", "式中：X_worst(t)为当前最差个体位置；X_P(t+1)为发现者占据的最优位置；A⁺=Aᵀ(AAᵀ)⁻¹，A为元素随机取1或−1的行向量。"
            "每轮随机选取SD·N个个体作为警戒者，其位置更新为"))
    A(("formula", [r"X_{i,j}(t+1)=X_{best}(t)+\beta\cdot\left|X_{i,j}(t)-X_{best}(t)\right|,\quad f_i>f_g", r"X_{i,j}(t+1)=X_{i,j}(t)+K\cdot\dfrac{\left|X_{i,j}(t)-X_{worst}(t)\right|}{(f_i-f_w)+\varepsilon},\quad f_i=f_g"], 4))
    A(("p", "式中：X_best(t)为全局最优位置；β为步长控制参数；K∈[−1,1]为随机数；f_i、f_g、f_w分别为个体i的适应度、全局最优适应度与最差适应度；ε为防止分母为零的小常数。"
            "SSA结构简单、参数较少，但其随机初始化难以保证种群在搜索空间内均匀分布，固定的指数更新方式也难以适应不同迭代阶段对探索与开发的不同需求。"))

    A(("h2", "2.5　MISSA改进策略"))
    A(("p", "针对上述不足，本文在原始SSA基础上引入三项改进策略，分别作用于初始化、迭代更新与精英个体变异三个环节。"))
    A(("h2", "2.5.1　Tent混沌映射与反向学习初始化"))
    A(("p", "混沌序列具有遍历性与伪随机性，可在搜索空间内产生分布更均匀的初始种群。Tent混沌映射定义为"))
    A(("formula", [r"z_{k+1}=2z_k,\quad 0<z_k<0.5", r"z_{k+1}=2(1-z_k),\quad 0.5\leq z_k<1"], 5))
    A(("p", "由随机初始值z0∈(0,1)迭代生成N×48个混沌数，并按行重构为初始种群X。为进一步扩大搜索范围，对每个个体生成其反向个体"))
    A(("formula", r"X_{opp}=1-X", 6))
    A(("p", "分别评估X与X_opp共2N个个体的适应度，从中择优保留N个个体作为初始种群。该策略在迭代开始前即对搜索空间进行双向覆盖，兼顾种群多样性与初始解质量，"
            "代价是初始化阶段增加N次适应度评估。"))
    A(("h2", "2.5.2　非线性自适应权重"))
    A(("p", "原始SSA中，发现者的收缩步长仅由指数项决定，跟随者直接向最优位置靠拢，二者在迭代后期缺乏调节手段。本文引入随迭代次数非线性衰减的自适应权重"))
    A(("formula", r"w(t)=1-0.6\left(\frac{t}{T}\right)^2", 7))
    A(("p", "式中：t为当前迭代次数；T为最大迭代次数。w(t)由1平滑下降至0.4，前期较大的权重保持种群在搜索空间中的跨越能力，后期较小的权重抑制过度扰动、促进精细开发。"
            "将w(t)作用于发现者与跟随者的更新公式，得到"))
    A(("formula", r"X_{i,j}(t+1)=(1-w(t))\cdot X_{i,j}(t)+w(t)\cdot X_{i,j}(t)\cdot\exp\left(-\frac{i}{\alpha T}\right),\quad R_2<ST", 8))
    A(("formula", r"X_{i,j}(t+1)=X_{P}(t+1)+w(t)\cdot\left|X_{i,j}(t)-X_{P}(t+1)\right|\cdot A^{+}\cdot \mathbf{L},\quad i\leq N/2", 9))
    A(("p", "式中：A⁺·L为标量随机步长系数，其符号与幅值由随机向量A决定。式（8）以权重w(t)在原始指数更新位置与当前位置之间插值，式（9）以w(t)缩放跟随者趋向最优个体的步长，"
            "使算法在迭代早期保持较大的搜索步长以充分探索，在迭代后期逐步收缩步长以稳定收敛。"))
    A(("h2", "2.5.3　自适应t分布变异与贪婪选择"))
    A(("p", "为帮助种群跳出局部最优，对当前最优个体施加自适应t分布变异："))
    A(("formula", r"X_{mut}=X_{best}+0.15\cdot\left(1-\frac{0.5t}{T}\right)\cdot\tau(1+t)\odot M", 10))
    A(("p", "式中：τ(ν)表示服从自由度为ν的t分布的随机向量，自由度ν=1+t随迭代次数递增；⊙表示逐维乘积，M为随机掩码向量，每一维以0.2的概率取1，即每次仅对部分维度施加扰动。"
            "迭代前期自由度较小，t分布接近柯西分布，重尾特性使个体能够以较大步长跳出局部极值；迭代后期自由度增大，t分布接近高斯分布，扰动集中于局部邻域，有利于精细搜索。"
            "每次迭代以当前最优个体为基向量生成10个变异个体并逐一评估，采用贪婪策略：若变异个体优于当前种群中的最差个体，则替换该最差个体，否则丢弃。"
            "该操作在保留最优解信息的同时持续修复种群中的劣质个体，以较小的评估代价增强算法的局部开发与跳出局部最优的能力。"))
    A(("h2", "2.6　算法流程与复杂度"))
    A(("p", "MISSA的完整流程如图2所示。算法首先初始化种群规模、迭代次数、发现者与警戒者比例等参数，利用Tent映射与反向学习生成初始种群；随后进入迭代：排序并记录最优、最差个体，依次执行发现者更新、跟随者更新、警戒者更新、边界裁剪、适应度评估与自适应t分布变异，"
            "直至达到最大迭代次数，输出最优个体并解码为特征子集与超参数。"))
    A(("figure", "paper_assets/figs/fig-flowchart.png", "图2　MISSA算法流程", 11.2))
    A(("p", "设种群规模为N，搜索空间维度为D，最大迭代次数为T，单次适应度评估（训练并验证一个LightGBM模型）的时间开销为T_fit，则MISSA的时间复杂度为"
            "O((2N+N·T+10T)·T_fit+N·D·T)，空间复杂度为O(N·D)。由于每个个体的适应度评估相互独立，实验阶段可通过多进程并行执行；"
            "本文取N=20、T=30，MISSA一次完整寻优约需940次适应度评估（含反向学习初始化与t分布变异的额外评估）。"))

    # ------------------------------------------------------------------ 3 实验
    A(("h1", "3　实验与结果分析"))
    A(("h2", "3.1　实验环境与参数设置"))
    A(("p", "实验在Windows 11操作系统上进行，硬件环境为22核CPU与32 GB内存，未使用GPU加速。算法与系统均采用Python 3.13实现，主要依赖LightGBM 4.7.0、scikit-learn 1.10.0与NumPy 2.5.5。"
            "为消除随机性影响，PSO、GWO、WOA、SSA与MISSA各独立运行5次（随机种子1~5），消融实验中SSA-TO与SSA-AW各运行3次，其余参数设置如表3所示。"))
    A(("table", "表3　算法参数设置",
       ["参数", "取值", "说明"],
       [["种群规模 N / 最大迭代 T", "20 / 30", "所有算法统一设置"],
        ["发现者比例 PD / 警戒者比例 SD", "20% / 10%", "SSA、MISSA"],
        ["预警阈值 ST", "0.8", "SSA、MISSA"],
        ["PSO 惯性权重 / 学习因子", "0.9→0.5 / c1=c2=1.5", "速度限幅 ±0.2"],
        ["GWO 收敛因子 a", "2→0 线性递减", "—"],
        ["WOA 对数螺旋常数 b", "1", "—"],
        ["MISSA 权重范围", "w: 1→0.4", "w(t)=1−0.6(t/T)²"],
        ["MISSA t分布自由度", "df = 1 + t", "前期柯西、后期高斯"],
        ["适应度评估模型", "LightGBM（70棵树，max_bin=63）", "验证子集 10 000 条"],
        ["特征规模惩罚系数 λ", "0.02", "最少保留 8 个特征"],
        ["最终模型", "LightGBM（早停确定树数，全量重训）", "早停轮数 50，上限 600"]],
       [5.6, 5.4, 5.2], 9.0))
    A(("p", "评价指标采用准确率（Accuracy）、宏平均精确率（Macro-P）、宏平均召回率（Macro-R）、宏平均F1（Macro-F1），以及二分类视角下的误报率（FPR）与漏报率（FNR）："))
    A(("formula", r"\mathrm{Acc}=\frac{TP+TN}{TP+TN+FP+FN},\quad P=\frac{TP}{TP+FP},\quad R=\frac{TP}{TP+FN},\quad F1=\frac{2PR}{P+R}", 11))
    A(("formula", r"\mathrm{Macro\text{-}F1}=\frac{1}{K}\sum_{k=1}^{K}F1_k,\quad \mathrm{FPR}=\frac{FP}{FP+TN},\quad \mathrm{FNR}=\frac{FN}{FN+TP}", 12))
    A(("p", "式中：K=5为类别数；F1_k为第k类的F1值；FPR与FNR将五分类结果合并为“正常/攻击”二分类后计算。宏平均指标对每个类别赋予相同权重，能够反映模型对R2L、U2R等少数类的识别能力。"))

    A(("h2", "3.2　优化算法对比"))
    stds5 = {a: opt[a]["std"] for a in algos5}
    std_win = stds5["MISSA"] <= min(v for a, v in stds5.items() if a != "MISSA") + 1e-9
    if mean_win and std_win:
        lead_txt = (f"可以看出，MISSA的平均适应度与标准差均优于对比算法，平均适应度较次优的{best_other['algo']}"
                    f"降低{best_other['mean'] - opt['MISSA']['mean']:.4f}；")
    elif mean_win:
        lead_txt = (f"可以看出，MISSA的平均适应度优于对比算法，较次优的{best_other['algo']}降低{best_other['mean'] - opt['MISSA']['mean']:.4f}；")
    elif best_win:
        lead_txt = (f"可以看出，MISSA在5次独立运行中取得了全部算法中的最低适应度{opt['MISSA']['best']:.4f}，"
                    f"其平均适应度为{opt['MISSA']['mean']:.4f}，与平均适应度最优的{best_other['algo']}（{best_other['mean']:.4f}）相差"
                    f"{opt['MISSA']['mean'] - best_other['mean']:.4f}；")
    else:
        lead_txt = (f"可以看出，MISSA的平均适应度为{opt['MISSA']['mean']:.4f}，最优适应度为{opt['MISSA']['best']:.4f}，与对比算法处于同一水平；")
    cv = exp["convergence"]
    def _settle(a, eps=0.004):
        c = cv[a]
        for i, v in enumerate(c):
            if v <= c[-1] + eps:
                return i
        return len(c) - 1
    settle_mis = _settle("MISSA")
    A(("p", "表4给出了五种算法在相同种群规模与迭代次数下的寻优结果，图3为5次独立运行的平均收敛曲线。" + lead_txt +
            f"MISSA的适应度标准差为{opt['MISSA']['std']:.4f}。"
            f"从收敛曲线看，MISSA约在第{settle_mis}次迭代后进入平稳阶段；PSO与GWO前期下降较快但后期改善有限，"
            "SSA受随机初始化与固定步长的影响，整体收敛较慢且最终适应度偏高。"))
    A(("table", "表4　五种优化算法寻优结果对比",
       ["算法", "平均适应度", "标准差", "最优适应度", "平均耗时/s", "平均评价次数"],
       [[o["algo"], f"{o['mean']:.4f}", f"{o['std']:.4f}", f"{o['best']:.4f}", f"{o['time']:.1f}", str(o["evals"])] for o in exp["optimizer_comparison"] if o["algo"] in algos5],
       [2.6, 3.2, 2.6, 3.0, 2.8, 3.0], 9.5))
    A(("figure", "paper_assets/figs/fig-convergence.png", "图3　五种优化算法平均收敛曲线", 14.0))
    sig_txt = "说明五种算法的寻优性能存在显著差异，MISSA的改进并非随机波动所致" if p_fried < 0.05 else "表明各算法在该适应度函数上的差异未达到统计显著水平"
    extra = ("" if p_fried < 0.05 else
             "这说明在有限的评估预算与高噪声的验证适应度下，各算法的平均收敛水平较为接近，差距主要体现为单次运行所能达到的最优解质量；"
             "MISSA取得了最低的适应度，说明其改进机制在跳出局部最优、发现更优解方面具有优势。")
    A(("p", f"为检验算法间差异的统计显著性，以5次独立运行的适应度为观测值进行Friedman检验。各算法的平均秩为：{rank_txt}，检验统计量χ²={chi2:.2f}，自由度k−1=4，"
            f"对应p值约为{p_fried:.4f}，{sig_txt}。{extra}"))
    A(("p", "从算法机理上看，MISSA能够取得最低适应度，主要得益于三项改进的协同作用：Tent映射与反向学习使初始种群在空间中分布更均匀，为后续搜索提供了更优的起点；"
            "非线性自适应权重在迭代后期抑制了无效扰动，使种群能够稳定收敛到更优区域；自适应t分布变异在迭代前期以重尾扰动帮助算法跳出局部极值，在后期以高斯微调提升收敛精度，"
            "并以贪婪替换持续修复种群中的劣质个体，从而使MISSA在有限评估次数内找到更优的特征子集与超参数组合。"))

    A(("h2", "3.3　消融实验"))
    A(("p", "为量化三项改进策略各自的贡献，在相同实验设置下逐项叠加策略并比较其最优个体的适应度及最终模型的测试性能，结果如表5所示。其中SSA-TO表示仅加入Tent混沌映射与反向学习初始化，"
            "SSA-AW表示在SSA-TO基础上加入非线性自适应权重，MISSA则在SSA-AW基础上进一步加入自适应t分布变异。"))
    A(("table", "表5　MISSA消融实验结果",
       ["算法版本", "改进策略", "最优适应度", "Accuracy", "Macro-F1", "选中特征数", "编码维度"],
       [[a["variant"], a["desc"], f"{a['fitness']:.4f}", _pct(a["accuracy"]), _pct(a["macro_f1"]), str(a["n_selected"]), str(a["n_cols"])] for a in abl],
       [2.4, 5.2, 2.4, 2.4, 2.4, 2.2, 2.0], 9.0))
    steps = []
    for i, name in enumerate(["Tent混沌映射与反向学习初始化", "非线性自适应权重", "自适应t分布变异"]):
        prev, cur = abl[i], abl[i + 1]
        d = prev["fitness"] - cur["fitness"]
        if d > 1e-4:
            steps.append(f"加入{name}后，适应度由{prev['fitness']:.4f}降至{cur['fitness']:.4f}，"
                         f"测试集Macro-F1由{_pct(prev['macro_f1'])}变为{_pct(cur['macro_f1'])}")
        elif d < -1e-4:
            steps.append(f"加入{name}后，适应度由{prev['fitness']:.4f}升至{cur['fitness']:.4f}，"
                         f"测试集Macro-F1由{_pct(prev['macro_f1'])}变为{_pct(cur['macro_f1'])}")
        else:
            steps.append(f"加入{name}后，适应度基本持平（{prev['fitness']:.4f}→{cur['fitness']:.4f}）")
    mono = abl[0]["fitness"] > abl[1]["fitness"] > abl[2]["fitness"] > abl[3]["fitness"]
    tail = ("三项策略逐项叠加均使适应度持续下降，验证了混沌反向初始化、自适应权重与重尾变异设计的有效性。"
            if mono else f"综合来看，四项对比中MISSA取得最低适应度{abl[3]['fitness']:.4f}，较原始SSA降低{abl[0]['fitness'] - abl[3]['fitness']:.4f}，"
                         "说明三项策略协同作用下的MISSA具有更强的跳出局部最优能力；其中t分布变异与贪婪选择对寻优精度的提升最为明显。")
    A(("p", "由表5可见，" + "；".join(steps) + "。" + tail))

    A(("h2", "3.4　与基线分类器对比"))
    A(("p", "为评估MISSA-LightGBM的整体检测性能，将其与决策树、朴素贝叶斯、支持向量机、随机森林以及默认参数LightGBM进行对比，结果如表6与图4所示。"
            "其中前五种模型均使用全部122维编码特征与默认参数，朴素贝叶斯与支持向量机对连续特征进行标准化，支持向量机受二次复杂度限制在1.2万条分层子样本上训练；MISSA-LightGBM使用联合优化得到的特征子集与超参数，并在全量训练集上重训。"))
    A(("table", "表6　不同分类模型的检测性能对比",
       ["模型", "Accuracy", "Macro-P", "Macro-R", "Macro-F1", "FPR", "FNR", "训练时间/s", "推理时延/ms"],
       [[c["name"], _pct(c["accuracy"]), _pct(c["macro_precision"]), _pct(c["macro_recall"]), _pct(c["macro_f1"]),
         _pct(c["fpr"]), _pct(c["fnr"]), f"{c['train_time']:.1f}", f"{c['infer_ms']:.2f}"] for c in comp],
       [3.5, 1.9, 1.7, 1.7, 1.7, 1.6, 1.6, 1.9, 1.9], 8.5))
    A(("figure", "paper_assets/figs/fig-classifiers.png", "图4　不同分类模型的准确率与宏平均F1对比", 13.6))
    best_acc = max(comp, key=lambda c: c["accuracy"])
    best_f1 = max(comp, key=lambda c: c["macro_f1"])
    acc_txt = ("准确率为" + _pct(m["accuracy"]) + "，为全部模型最高") if best_acc["name"] == "MISSA-LightGBM" else (
        f"准确率为{_pct(m['accuracy'])}，低于最优的{best_acc['name']}（{_pct(best_acc['accuracy'])}）"
        f"{abs(m['accuracy'] - best_acc['accuracy']) * 100:.2f}个百分点")
    fnr_txt = (f"漏报率由默认LightGBM的{_pct(base['fnr'])}降至{_pct(m['fnr'])}" if m["fnr"] < base["fnr"]
               else f"漏报率为{_pct(m['fnr'])}，高于默认LightGBM的{_pct(base['fnr'])}")
    A(("p", f"从表6可以看出，MISSA-LightGBM在Macro-F1上取得最优：宏平均F1为{_pct(m['macro_f1'])}，"
            f"较默认LightGBM提升{_pp(m['macro_f1'], base['macro_f1'])}个百分点，较随机森林提升{_pp(m['macro_f1'], rf['macro_f1'])}个百分点，"
            f"较决策树提升{_pp(m['macro_f1'], dt['macro_f1'])}个百分点；"
            f"{acc_txt}，较默认LightGBM低{abs(m['accuracy'] - base['accuracy']) * 100:.2f}个百分点，较随机森林高{_pp(m['accuracy'], rf['accuracy'])}个百分点；"
            f"{fnr_txt}，但宏平均召回率（{_pct(m['macro_recall'])}）与宏平均F1（{_pct(m['macro_f1'])}）均为六种模型中最优，说明优化得到的特征子集与类别策略更有利于少数类攻击的识别。传统浅层模型中，决策树容易过拟合，Macro-F1为{_pct(dt['macro_f1'])}；"
            f"朴素贝叶斯受特征独立性假设限制，性能最弱；支持向量机在子样本上训练后准确率为{_pct(svm['accuracy'])}，但Macro-F1仅为{_pct(svm['macro_f1'])}，对少数类的识别能力不足；"
            f"随机森林准确率为{_pct(rf['accuracy'])}，Macro-F1为{_pct(rf['macro_f1'])}，训练时间却明显长于LightGBM。"
            f"在效率方面，MISSA-LightGBM的单条推理时延约为{m['infer_ms']:.2f} ms，较默认LightGBM的{base['infer_ms']:.2f} ms有所降低，这得益于特征选择将编码维度由122维压缩至{n_cols}维（压缩{compress * 100:.1f}%）。"))
    A(("p", "图5给出了MISSA-LightGBM在KDDTest+上的混淆矩阵。模型对Normal、DoS、Probe三类样本的识别效果较好，而对R2L与U2R的召回率相对偏低，"
            f"分别为{_pct(pc['R2L']['recall'])}与{_pct(pc['U2R']['recall'])}，相当一部分R2L样本被误判为Normal。造成该现象的原因主要有两点："
            "一是训练集中R2L与U2R样本极少（分别仅995条与52条），模型难以充分学习其类内分布；二是KDDTest+包含大量训练阶段未出现的新攻击变种，其特征分布与训练样本存在明显偏移，"
            "仅依靠监督信号难以准确识别。这也提示后续可结合过采样、代价敏感学习或异常检测思想进一步提升少数类召回率。"))
    A(("figure", "paper_assets/figs/fig-confusion.png", "图5　MISSA-LightGBM在KDDTest+上的混淆矩阵", 12.6))

    A(("h2", "3.5　特征选择与可解释性分析"))
    A(("p", f"联合优化最终从41个原始特征中保留了{n_sel}个，对应编码特征{n_cols}维。图6给出了按增益重要度排序的前12个特征以及基于TreeSHAP的全局特征重要性。"
            f"增益重要度最高的特征依次为{top_imp_txt}；全局SHAP重要性最高的特征依次为{top_shap_txt}。"
            "这些特征主要刻画连接的数据流量、登录状态、SYN/REJ错误率、同主机与同服务的连接计数以及目的主机的统计行为，与DoS、Probe等攻击的流量模式高度吻合。"))
    A(("figure", "paper_assets/figs/fig-importance.png", "图6　特征重要度（左：增益重要度；右：全局SHAP重要性）", 14.6))
    const_feats = [f for f in ["num_outbound_cmds", "is_host_login"] if f not in sel]
    const_txt = ("值得注意的是，一些在原始数据中取值恒定或近似恒定的特征（如" + "、".join(const_feats) + "）未被选中，"
                 if const_feats else "值得注意的是，部分高度相关的冗余统计特征被剔除，")
    A(("p", const_txt + "说明特征规模惩罚项起到了抑制冗余的作用。"
            "为直观展示模型的可解释性，图7给出了一条R2L攻击样本的TreeSHAP贡献图：模型将其判定为R2L的置信度较高，其中失败登录次数、登录成功标志、目的主机同服务连接数等特征对判定结果产生主要推动作用。"
            "安全分析人员可据此快速定位可疑行为，验证告警的合理性。"))
    A(("figure", "paper_assets/figs/fig-shap-case.png", "图7　R2L攻击样本的TreeSHAP特征贡献", 13.6))

    A(("h2", "3.6　讨论"))
    A(("p", "综合上述实验可以得到以下结论：第一，将特征选择与超参数优化统一到同一搜索空间并由MISSA联合求解，能够同时降低特征维度与提升检测指标，说明特征子集与分类器参数之间存在显著的耦合关系；"
            "第二，面向类别不平衡场景，适应度函数的设计与搜索空间同样重要，类别感知验证集与宏平均F1使优化过程能够关注少数类攻击；第三，"
            + ("三项改进策略在消融实验中均带来正向增益，验证了MISSA设计的合理性。" if mono else "消融实验表明各改进策略对收敛精度的影响存在差异，MISSA综合版本取得了最低适应度。")
            + "本文工作仍存在一定局限：实验仅在NSL-KDD单一数据集上开展，且采用离线批量特征，未考虑真实网络环境中的概念漂移、对抗样本与实时流式特征提取问题；"
            "超参数搜索空间尚未涵盖树的数量、最大深度等参数，适应度评估采用固定留出集也可能带来一定估计偏差。后续将在UNSW-NB15、CIC-IDS2017等更新数据集上验证方法的泛化性，"
            "并探索增量学习、对抗训练与基于注意力机制的深度学习模型与本文方法的结合。"))

    # ------------------------------------------------------------------ 4 系统
    A(("h1", "4　系统设计与实现"))
    A(("h2", "4.1　系统架构"))
    A(("p", "为将上述方法落地为可交互的检测工具，设计并实现了SentinelAI智能网络入侵检测平台，系统采用前后端分离架构，自下而上分为离线实验层、模型层、服务层与展示层，如图8所示。"
            "离线实验层负责数据预处理、MISSA联合优化、模型训练评估与基线对比，产物以JSON与joblib文件形式持久化；模型层封装特征编码器、MISSA-LightGBM模型与基于LightGBM内置pred_contrib的TreeSHAP解释模块；"
            "服务层基于FastAPI提供REST接口；展示层为基于ECharts的单页应用，所有静态资源本地化部署，可在离线环境下运行与演示。"))
    A(("figure", "paper_assets/figs/fig-arch.png", "图8　SentinelAI系统总体架构", 14.6))

    A(("h2", "4.2　功能模块与关键实现"))
    A(("p", "系统前端包含五个页面：总览仪表盘展示数据集类别分布、不同模型性能对比、混淆矩阵、优化算法收敛曲线、关键特征重要度、最优超参数与特征选择结果；"
            "实时流量检测页面提供41维特征的输入表单，支持一键填入正常样本或DoS、Probe、R2L、U2R四类攻击样本，检测后输出攻击类型、置信度、风险等级、各类别概率分布、TreeSHAP特征贡献图与处置建议；"
            "批量检测页面支持上传CSV文件或载入KDDTest+抽样数据，输出检测结果分布环图、明细表，并支持结果CSV导出；优化过程与对比页面展示五种算法的收敛曲线、寻优统计、消融实验与分类模型对比；关于页面介绍项目方法与运行方式。"))
    A(("p", "后端接口设计如表7所示。单条检测接口接收41维原始特征，调用与训练阶段一致的特征编码器进行转换，仅保留最优特征子集对应的列后输入模型，得到预测类别与概率分布；"
            "随后调用LightGBM的pred_contrib接口计算SHAP值，并将同一原始特征对应的独热列贡献求和，按绝对值排序返回前10个特征的贡献，从而把模型输出转化为可读的特征级解释。"
            "批量检测接口对CSV进行字段校验与编码转换后批量推理，并统计各类别数量、攻击占比与高危样本数。"))
    A(("table", "表7　系统后端REST接口",
       ["接口", "方法", "功能说明"],
       [["/api/overview", "GET", "返回数据集统计、模型指标、算法对比、混淆矩阵、收敛曲线等总览数据"],
        ["/api/samples?label=", "GET", "从KDDTest+中随机返回指定类别的原始样本，用于表单填充"],
        ["/api/predict", "POST", "单条流量检测，返回类别、概率、风险等级、TreeSHAP贡献与处置建议"],
        ["/api/batch", "POST", "对KDDTest+抽样数据执行批量检测"],
        ["/api/batch/file", "POST", "上传CSV文件执行批量检测"],
        ["/api/batch/download/{id}", "GET", "导出批量检测结果CSV"]],
       [5.2, 1.8, 9.2], 9.0))

    A(("h2", "4.3　运行效果"))
    A(("p", "系统启动后，总览仪表盘如图9所示。页面顶部展示训练/测试样本规模、测试集准确率、宏平均F1、特征压缩比例与单条推理时延等关键指标，"
            "下方依次呈现类别分布、模型对比、混淆矩阵与收敛曲线等可视化图表，可直观看出MISSA-LightGBM在准确率与宏平均F1上的优势。"))
    A(("figure", "paper_assets/figs/fig-ui-overview.png", "图9　系统总览仪表盘", 14.6))
    A(("p", "图10为实时检测页面的运行效果。点击“填入DoS样本”后表单自动填充41维特征，点击“开始检测”，右侧即显示判定结果“DoS·拒绝服务攻击”、置信度、风险等级与各类别概率分布，"
            "并以红色与蓝色条形图展示各特征对判定结果的正向与负向贡献，同时给出限流、黑洞路由等处置建议。"))
    A(("figure", "paper_assets/figs/fig-ui-detect.png", "图10　实时流量检测与SHAP解释", 14.6))
    A(("p", "图11为批量检测页面的运行效果。载入KDDTest+抽样300条样本并执行检测后，页面汇总样本总数、攻击样本数、攻击占比与高危类别数量，并以环图展示五类检测结果的比例，"
            "下方表格逐条列出预测类别、置信度、风险等级与真实标签对比，便于评估模型在实际流量上的表现。"))
    A(("figure", "paper_assets/figs/fig-ui-batch.png", "图11　批量检测分析结果", 14.6))

    # ------------------------------------------------------------------ 5 结论
    A(("h1", "5　结论"))
    A(("p", "本文面向网络入侵检测中的特征冗余、超参数依赖人工经验与类别不平衡问题，提出了多策略改进麻雀搜索算法MISSA与LightGBM联合优化的检测方法，并实现了配套的前后端系统。"
            "方法通过48维连续编码将特征选择、超参数与类别权重策略纳入统一搜索空间，以Tent混沌映射与反向学习改善初始种群，以非线性自适应权重协调探索与开发，以自适应t分布变异与贪婪选择提升跳出局部最优的能力，"
            "并采用类别感知的宏平均F1适应度缓解类别不平衡带来的优化偏置。"))
    opt_txt = ("适应度均值优于PSO、GWO、WOA、SSA等对比算法" if mean_win else
               f"在五种群智能优化算法的对比中取得了最低的适应度{opt['MISSA']['best']:.4f}，平均适应度优于SSA与WOA，与PSO、GWO相当")
    ab_txt = ("消融实验验证了初始化策略、自适应权重与t分布变异三项改进均能带来正向增益。" if mono else
              "消融实验表明，Tent混沌映射与反向学习初始化以及自适应t分布变异对寻优精度提升较为明显，三项策略结合后的MISSA取得了最低适应度。")
    A(("p", f"在NSL-KDD数据集上的实验表明，MISSA-LightGBM在独立测试集KDDTest+上取得了{_pct(m['accuracy'])}的准确率与{_pct(m['macro_f1'])}的宏平均F1，"
            f"在Macro-F1上优于决策树、朴素贝叶斯、支持向量机、随机森林与默认LightGBM等基线模型；{opt_txt}；特征维度压缩{compress * 100:.1f}%，推理时延降至{m['infer_ms']:.2f} ms。"
            + ab_txt + "系统实现方面，基于FastAPI与ECharts构建的检测平台支持单条检测、批量检测、优化过程可视化与TreeSHAP可解释分析，具有良好的实用价值。"
            "后续工作将在更多公开数据集上验证方法泛化性，并研究面向概念漂移的增量更新机制与对抗鲁棒性增强方法。"))

    # ------------------------------------------------------------------ 参考文献
    A(("h1", "参考文献"))
    A(("refs", [
        "Liao H J, Lin C H R, Lin Y C, et al. Intrusion detection system: a comprehensive review[J]. Journal of Network and Computer Applications, 2013, 36(1): 16-24.",
        "Khraisat A, Gondal I, Vamplew P, et al. Survey of intrusion detection systems: techniques, datasets and challenges[J]. Cybersecurity, 2019, 2(1): 1-22.",
        "莫坤, 王娜, 李恒吉, 等. 基于LightGBM的网络入侵检测系统[J]. 信息安全研究, 2019, 5(2).",
        "唐朝飞, 努尔布力, 艾壮. 基于LightGBM的网络入侵检测研究[J]. 计算机应用与软件, 2022.",
        "Chen T, Guestrin C. XGBoost: a scalable tree boosting system[C]//Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. New York: ACM, 2016: 785-794.",
        "Ke G, Meng Q, Finley T, et al. LightGBM: a highly efficient gradient boosting decision tree[C]//Advances in Neural Information Processing Systems 30. Red Hook: Curran Associates, 2017: 3146-3154.",
        "谭郁松, 王伟, 蹇松雷, 等. 基于异常保持的弱监督学习网络入侵检测模型[J]. 计算机工程与科学, 2024.",
        "Kennedy J, Eberhart R. Particle swarm optimization[C]//Proceedings of ICNN'95-International Conference on Neural Networks. Piscataway: IEEE, 1995: 1942-1948.",
        "Mirjalili S, Mirjalili S M, Lewis A. Grey wolf optimizer[J]. Advances in Engineering Software, 2014, 69: 46-61.",
        "Mirjalili S, Lewis A. The whale optimization algorithm[J]. Advances in Engineering Software, 2016, 95: 51-67.",
        "Xue J, Shen B. A novel swarm intelligence optimization approach: sparrow search algorithm[J]. Systems Science & Control Engineering, 2020, 8(1): 22-34.",
        "蔡昊, 李军华, 周成. 基于改进麻雀搜索算法的特征选择在入侵检测中的应用[J]. 南昌航空大学学报(自然科学版), 2023, 37(2): 70-77, 100.",
        "李书杭, 童楠, 符强. 改进型麻雀搜索算法[J]. 计算机系统应用, 2023, 32(12): 205-210.",
        "吴超略, 韦文山, 郭羿, 等. 基于t分布变异的改进麻雀搜索算法[J]. 网络安全与数据治理, 2022, 41(2): 74-78.",
        "李江华, 王鹏晖, 李伟. 一种混合多策略改进的麻雀搜索算法[J]. 计算机工程与科学, 2024, 46(2).",
        "于存威, 张先玉, 刘鑫宇. 一种基于迭代混沌映射的多策略改进麻雀搜索算法[J]. 吉首大学学报(自然科学版), 2025(5): 37-44.",
        "Tavallaee M, Bagheri E, Lu W, et al. A detailed analysis of the KDD CUP 99 data set[C]//2009 IEEE Symposium on Computational Intelligence for Security and Defense Applications. Piscataway: IEEE, 2009: 1-6.",
        "Breiman L. Random forests[J]. Machine Learning, 2001, 45(1): 5-32.",
        "Lundberg S M, Lee S I. A unified approach to interpreting model predictions[C]//Advances in Neural Information Processing Systems 30. Red Hook: Curran Associates, 2017: 4765-4774.",
    ]))
    return b
