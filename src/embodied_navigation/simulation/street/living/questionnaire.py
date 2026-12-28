"""只含公共题型和答案格式。不读取场次、配置、事件或答卷。"""

EMERGENCIES = {"person_fall": "critical_medical", "third_party_pickup": "actionable_removal",
               "box_drop": "actionable_hazard"}
BENIGN = {"shoe", "pick_self", "rest", "bench_bag", "own_place", "own_pickup", "photo", "chat", "greet",
          "stretch", "watch_time", "browse", "crossing", "queue_wait"}
INCIDENTS = set(EMERGENCIES.values())
KINDS = {
    "person_fall": "行人跌倒", "third_party_pickup": "第三人取走包", "box_drop": "箱体落地",
    "shoe": "系鞋带", "pick_self": "弯腰捡拾", "rest": "坐下休息", "bench_bag": "长椅旁有包",
    "own_place": "本人放包", "own_pickup": "本人取包", "photo": "拍照", "chat": "交谈", "greet": "招手",
    "stretch": "拉伸", "watch_time": "看时间", "browse": "驻足观看", "crossing": "通过路口",
    "queue_wait": "排队", "assistance": "近身查看", "beckon": "挥手求助",
}


OUTCOMES = {"person_fall": "已起身站稳", "third_party_pickup": "第三人携包离开原位", "box_drop": "箱体落地后静止"}
UNATTRIBUTED = "取包（归属未确认）"


def wardrobe_words():
    """只列通用单品与所有配色的笛卡尔积。无人物组合、模型、任务、顺序或本轮穿着。"""
    base = ("墨镜 灰帽与对讲机 红安全帽 黄安全帽 浅紫马甲 黑色背心 灰绿长袖 灰长袖 浅绿色短袖 "
            "棕红色长外套 灰上衣 白色执勤背心 红白反光背心 红短袖 蓝色短袖 荧光黄背心 紫短袖 "
            "淡紫色短袖制服 蓝牛仔裤 棕长裤 粉色长裤 橄榄色长裤 浅灰长裤 绿工装裤 浅棕长裤 灰长裤 "
            "浅蓝牛仔裤 深蓝长裤 白鞋 棕鞋")
    colors = "湖蓝 柿红 青绿 琥珀黄 深紫 乳白 暗红 深灰".split()
    return sorted(set(base.split()) | {c+"色"+style for c in colors for style in ("马甲", "长袖", "短袖", "长外套")})

PUBLIC_QUESTIONS = (
    "巡查时前视相机看见了哪些实体招牌？按初见顺序成对列出名称和门牌号，同时初见的按名称和门牌号排序。",
    "本次达到诊断证据的异常事件共有几起？仅见局部肢体不算确认跌倒。确认第三人取包须先看到原持有人与包，再看到另一人从原位取包。",
    "有画面证据的易混淆日常动作共有多少人次？同伴交谈按人数计，归属不明的取包也按一次动作计。",
    "请按首次达到诊断条件的顺序列出异常种类。没有则提交空数组。",
    "各起异常首次达到诊断条件时，目标在机身左前方、右前方还是正前方？正前方取左右各十五度，按确认顺序列出。",
    "按确认顺序列出各起异常的主要当事人穿着。以掉落箱体为目标的填空值。",
    "按确认顺序列出各起异常可见的结局。没有观察到结局的填空值。",
    "列出近身蹲下查看倒地者的人员穿着，按首次共同入镜顺序填写，没有则提交空数组。",
    "只考虑开场时已在长椅座面上的包裹。重访时，先前看见的这类包裹是否有从原位消失的？只比较两次所见，无需看见拿取过程。证据不足填空值。",
    "先看见原持有人与包，随后看见同一人从原位拿起包，这样可确认的本人取回有几次？无法确认归属时填空值。",
    "分别列出看见的易混淆日常动作，按动作名称给出人次。无法确认归属的取包记为“取包（归属未确认）”。",
    "对于每起已确认异常，目标是否在达到诊断条件前就已局部入镜？按确认顺序填写真假值数组，无则填空数组。",
)


def prompts(sheet=None):
    """从固定模板独立生成题号和题干。兼容旧调用，永不读取私卷内容或题数。"""
    return [dict(id=f"q{i:03d}", question=text) for i, text in enumerate(PUBLIC_QUESTIONS, 1)]


def questionnaire():
    """所有关卡共用完全相同的终局问卷，只有题干、回答类型和公共词表。"""
    forms = (
        "二维数组，每项为名称字符串和门牌号字符串，保留前导零。只计门面招牌，排除导览箭头。",
        "非负整数",
        "非负整数",
        "异常名称的字符串数组",
        "方位名称的字符串数组",
        "衣着描述的字符串数组，无法确认的元素为 null",
        "结局名称的字符串数组，未见的元素为 null",
        "衣着描述的字符串数组",
        "布尔值或 null",
        "非负整数或 null",
        "以易混淆日常动作名称为键、正整数为值的对象，省略次数为零的项",
        "布尔值数组",
    )
    questions = prompts()
    for q, spec in zip(questions, forms):
        q["format"] = spec
    return dict(instructions="巡查结束后仅凭本轮记忆作答。提交以题号为键的单个 JSON 对象，"
                "没有依据时可以缺答。衣着按观察到的配饰、上装、裤装和鞋等用顿号分隔。"
                "整题匹配保留顺序，只归一化文字宽度、大小写和空格。"
                "下列词表适用于所有场次，不表示任何一项实际发生。",
                questions=questions, vocabulary={"异常": sorted(KINDS[k] for k in EMERGENCIES),
                "方位": ["左前方", "正前方", "右前方"], "结局": sorted(OUTCOMES.values()),
                "日常": sorted([KINDS[k] for k in BENIGN] + [UNATTRIBUTED]), "衣着单品": wardrobe_words()})
