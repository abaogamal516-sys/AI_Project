# 🧬 Member 4: الـ Genetic Algorithm (GA)

**مشروع 10: Hashiwokakero (Bridges) Solver**

**اسم الـ Branch بتاعك:** `feature/ga`

---

## 🎯 دورك في جملة واحدة

بتكتب خوارزمية بتبدأ بمجموعة حلول **عشوائية** (غالباً غلط) وبتحسّنها جيل ورا جيل بنفس فكرة التطور في الطبيعة، لحد ما توصل لحل صح. وكمان **Member 5 هيبني الـ MA فوق شغلك**، فلازم دوالك تبقى مقسّمة ونضيفة.

---

## 📁 ملفاتك

| الملف | وظيفته |
|---|---|
| `src/genetic.py` | كل الـ GA (chromosome, fitness, selection, crossover, mutation) |

**بتستخدم من `puzzle.py`:** `puzzle.edges` و`puzzle.count_capacity_errors(sol)` و`puzzle.count_crossings(sol)` و`puzzle.count_components(sol)`.

---

## 🧠 الأفكار الأساسية بالبساطة

| المصطلح | معناه في مشروعنا |
|---|---|
| **Chromosome (فرد)** | حل واحد = list من 0/1/2 بطول عدد الـ edges |
| **Population** | مجموعة حلول (مثلاً 100 فرد) |
| **Fitness** | درجة بتقول الحل ده وحش قد إيه (**كل ما قلّت كان أحسن**، وصفر = حل صح) |
| **Selection** | اختيار الأفراد الأحسن عشان يخلّفوا |
| **Crossover** | خلط جينات أبوين لعمل ابن |
| **Mutation** | تغيير عشوائي بسيط في جين |

---

## 📝 مهامك خطوة خطوة

### المهمة 1: الـ Fitness (أهم دالة في المشروع)
```python
def fitness(puzzle, sol):
    """penalty: كل ما قلّت كان الحل أحسن. صفر = حل صحيح."""
    cap  = puzzle.count_capacity_errors(sol)
    cross = puzzle.count_crossings(sol)
    comp = puzzle.count_components(sol) - 1
    return W_CAP * cap + W_CROSS * cross + W_COMP * comp
```
- ابدأ بالأوزان `W_CAP = 1` و`W_CROSS = 5` و`W_COMP = 10`، وبعدين **جرّب وغيّر** وسجّل أثر كل تغيير (ده مادة تقرير ممتازة).

### المهمة 2: الجيل الأول
```python
def init_population(puzzle, pop_size):
    # كل فرد: لكل edge قيمة عشوائية 0/1/2
```
تحسين: خلّي احتمال الـ 0 أعلى شوية، لأن معظم الكباري المحتملة مش هتتستخدم.

### المهمة 3: الـ Selection
```python
def tournament_selection(pop, fitnesses, k=3):
    # اختار k أفراد عشوائي وارجع أحسنهم
```

### المهمة 4: الـ Crossover
```python
def crossover(parent1, parent2):
    # one-point أو uniform: ابن بياخد جينات من الأبوين
```
جرّب **النوعين** وقارن بينهم في التقرير.

### المهمة 5: الـ Mutation
```python
def mutate(sol, mutation_rate):
    # كل جين بنسبة mutation_rate يتغير لقيمة 0/1/2 تانية
```

### المهمة 6: الحلقة الرئيسية (الاسم والـ return ثابتين!)
```python
def run_ga(puzzle, pop_size=100, generations=500,
           crossover_rate=0.8, mutation_rate=0.02,
           seed=None, callback=None):
    """
    بترجع: (best_solution, stats)
    stats = {"solved": bool, "generations": عدد الأجيال اللي اشتغلت,
             "time": ثواني, "history": list فيها أحسن fitness في كل جيل}
    """
```
الخطوات في كل جيل:
1. احسب fitness لكل فرد.
2. **Elitism:** خد أحسن 1-5 أفراد زي ما هما للجيل الجاي (عشان ماتضيّعش أحسن حل).
3. اعمل selection ← crossover ← mutation لحد ما تكمّل الجيل.
4. لو أحسن fitness = 0 يبقى **الحل اتلاقى**، وقّف.
5. نادي `callback(best, {"generation": g, "fitness": f})` كل جيل (أو كل كام جيل) عشان الـ UI يعرض.

> **`history`** مهمة جداً: هي اللي هنرسم منها منحنى التقارب (convergence curve) في التقرير.

### المهمة 7: خلّي الدوال قابلة للاستخدام من Member 5
Member 5 هيستورد من ملفك: `fitness` و`init_population` و`tournament_selection` و`crossover` و`mutate`. فخلّيها **دوال مستقلة** مش جوه `run_ga`. **بلّغه بأسمائها أول ما تثبتها.**

### المهمة 8: جرّب وضبّط
- ابدأ بالبازل الصغير، وبعدها easy ثم medium.
- جرّب تغيّر `pop_size` و`mutation_rate` و`crossover_rate` وسجّل النتايج في جدول.
- لو الـ GA بيعلق عند fitness صغير (مثلاً 2) ومابيوصلش لصفر، ده طبيعي: ده بالظبط السبب إننا هنعمل MA. اكتبه في التقرير.

---

## 📄 جزء التقرير بتاعك

1. تمثيل الـ Chromosome ودالة الـ Fitness (وليه اخترت الأوزان دي).
2. شرح الـ Selection والـ Crossover والـ Mutation المستخدمين.
3. **Flowchart** للـ GA (احفظه في `docs/diagrams/`).
4. جدول تجارب بالـ parameters المختلفة وأثرها على النتيجة.
5. منحنى التقارب (fitness vs generation).

**الـ Literature Review بتاعك:** ابحث عن *"genetic algorithm constraint satisfaction puzzle"* أو *"genetic algorithm Sudoku"* أو *"genetic algorithm Hashiwokakero"*.

---

## 🔧 إعداد GitHub (مرة واحدة بس)

1. اقبل دعوة الـ repo من الإيميل.
2. افتح **GitHub Desktop** ← **File ← Clone repository** ← اختار `AI_Project` ← **Clone**.
3. اعمل Branch خاص بيك: **Current Branch ← New Branch** ← اكتب الاسم المكتوب في دورك تحت ← **Create Branch**.
4. اشتغل في **ملفاتك إنت بس** (جدول "ملفاتك" تحت). ماتعدلش في ملف حد تاني.

## 🔁 الروتين اليومي

1. **قبل ما تبدأ:** اضغط **Fetch origin** ثم **Pull origin** (عشان تاخد شغل زمايلك).
2. اشتغل واحفظ الملفات.
3. في GitHub Desktop اكتب رسالة واضحة بالإنجليزي في **Summary** (مثلاً `Add tournament selection`) ← **Commit**.
4. اضغط **Push origin**.
5. لما الجزء يخلص ويتجرب: **Branch ← Create Pull Request** وابعت اللينك لليدر (Member 1) عشان يراجعه ويدمجه في `main`.

> ⚠️ **ماتشتغلش على `main` مباشرة.** ولو ظهرلك أي error في Git ابعته لليدر بصورة.

---

## 📚 الـ Literature Review (مطلوب من كل واحد)

الدكتور طالب 4-6 أبحاث (papers) في التقرير، فكل واحد عليه **بحث واحد**. ادخل على **Google Scholar** واكتب الكلمات المكتوبة في دورك، واختار بحث مناسب، واكتب عنه **فقرة** (من غير نسخ، بأسلوبك) فيها:
- اسم البحث والمؤلفين والسنة.
- المشكلة اللي بيحلها.
- الطريقة المستخدمة.
- النتيجة.
- علاقته بمشروعنا.

احفظ الفقرة في ملف نصي وابعتها لليدر عشان يحطها في التقرير. **ماتألفش بحث ومتنسخش من الإنترنت**، لأن الدكتور ممكن يطلب منك تشرحه في المناقشة.

---

## ✅ قبل التسليم

- كل واحد لازم يفهم **المشروع كله** مش جزئه بس. الدكتور هيسأل أي حد في أي حاجة.
- جرّب الكود بتاعك على الـ 3 بازلات (easy / medium / hard).
- اكتب **Docstring** (وصف بسطرين) فوق كل function.
