"""English and Persian interface copy for the research demo."""

TEXT = {
    "title": ("ECR-Lite: attachment style estimator", "برآورد سبک دلبستگی با ECR-Lite"),
    "privacy": ("Research demo. The app keeps answers in this session and does not save them to disk.",
                "نمونهٔ پژوهشی. پاسخ‌ها در همین نشست می‌مانند و برنامه آن‌ها را روی دیسک ذخیره نمی‌کند."),
    "persian_pilot": ("Persian translation pilot", "پایلوت ترجمهٔ فارسی"),
    "pilot_warning": ("Draft translation awaiting psychometric validation.",
                      "ترجمهٔ اولیه در انتظار بازبینی مستقل و اعتبارسنجی روان‌سنجی است."),
    "pilot_intro": ("Answer all 36 statements about your experience in romantic relationships.",
                    "هر ۳۶ گزاره را بر اساس تجربهٔ معمول خود در رابطه‌های عاطفی پاسخ دهید."),
    "preview_warning": ("These estimates use the English calibration as a research preview.",
                        "این برآورد آزمایشی بر اساس کالیبراسیون انگلیسی است."),
    "type": ("Test type", "نوع آزمون"),
    "adaptive": ("Adaptive", "تطبیقی"),
    "fixed": ("Fixed ({n} questions)", "ثابت ({n} سؤال)"),
    "engine": ("Adaptive engine", "موتور آزمون تطبیقی"),
    "gaussian": ("Gaussian", "گاوسی"),
    "irt": ("Ordinal IRT (experimental)", "IRT ترتیبی (آزمایشی)"),
    "adaptive_intro": ("Each answer helps choose the next question. The test stops at the selected certainty.",
                       "هر پاسخ به انتخاب سؤال بعدی کمک می‌کند. آزمون با رسیدن به سطح اطمینان انتخابی پایان می‌یابد."),
    "precision": ("Stopping certainty", "اطمینان لازم برای پایان"),
    "start": ("Start", "شروع"),
    "restart": ("Start over", "شروع دوباره"),
    "question": ("Question {n}", "سؤال {n}"),
    "certainty": ("Lower certainty across the two scores: {p:.0%}", "اطمینان در بُعد نامطمئن‌تر: {p:.0%}"),
    "next": ("Next", "بعدی"),
    "finish": ("Finish now", "پایان آزمون"),
    "answer": ("Please choose an answer.", "لطفاً یک گزینه انتخاب کنید."),
    "answer_all": ("Please answer every statement.", "لطفاً به همهٔ گزاره‌ها پاسخ دهید."),
    "fixed_intro": ("The same {n} statements for everybody.", "همه به همین {n} گزاره پاسخ می‌دهند."),
    "estimate": ("Estimate my style", "برآورد سبک دلبستگی"),
    "score": ("Calculate scores", "محاسبهٔ نمره‌ها"),
    "pilot_scores": ("Full-form scores (1–5)", "نمره‌های فرم کامل (۱ تا ۵)"),
    "download": ("Download my raw responses (CSV)", "دانلود پاسخ‌های خام من (CSV)"),
    "download_note": ("This file contains your answers. Share it only if you choose to participate in a study.",
                      "این فایل حاوی پاسخ‌های شماست. فقط اگر مایل به شرکت در پژوهش هستید آن را به اشتراک بگذارید."),
    "result": ("Most likely style: {style} ({p:.0%})", "محتمل‌ترین سبک: {style} ({p:.0%})"),
    "based_on": ("Based on {n} questions.", "بر اساس {n} سؤال."),
    "uncertain": ("At least one score is close to its cut-off. Consider the two continuous scores, too.",
                  "دست‌کم یکی از نمره‌ها به مرز دسته‌بندی نزدیک است. به هر دو نمرهٔ پیوسته هم توجه کنید."),
    "anxiety": ("Anxiety", "اضطراب دلبستگی"),
    "avoidance": ("Avoidance", "اجتناب دلبستگی"),
    "estimated": ("Estimated scores (1–5)", "نمره‌های برآوردی (۱ تا ۵)"),
    "explanation": ("Scores describe two continuous dimensions. Attachment can vary with time and relationships. "
                    "This questionnaire estimate is for research and educational use.",
                    "این نمره‌ها دو بُعد پیوسته را توصیف می‌کنند. دلبستگی ممکن است با زمان و رابطه تغییر کند. "
                    "این برآورد کاربرد پژوهشی و آموزشی دارد."),
}

STYLES = {
    "secure": ("Secure", "ایمن"),
    "anxious": ("Anxious", "اضطرابی"),
    "avoidant": ("Avoidant", "اجتنابی"),
    "fearful-avoidant": ("Fearful-avoidant", "ترسان‌ـ‌اجتنابی"),
}

DESCRIPTIONS = {
    "secure": ("Comfortable with closeness and independence, with less worry about rejection.",
               "با صمیمیت و استقلال احساس راحتی می‌کند و نگرانی کمتری از طرد شدن دارد."),
    "anxious": ("Seeks closeness and reassurance and may worry about a partner's availability.",
                "به دنبال صمیمیت و اطمینان خاطر است و ممکن است نگران در دسترس بودن شریک عاطفی باشد."),
    "avoidant": ("Values self-reliance and may feel uneasy with closeness or dependence.",
                 "برای استقلال ارزش قائل است و ممکن است با صمیمیت یا تکیه کردن به دیگری احساس راحتی نکند."),
    "fearful-avoidant": ("Wants closeness and may feel both uneasy with intimacy and worried about rejection.",
                         "صمیمیت می‌خواهد و ممکن است هم از نزدیکی احساس ناراحتی کند و هم نگران طرد شدن باشد."),
}

LIKERT = (
    ("Strongly disagree", "Disagree", "Neutral", "Agree", "Strongly agree"),
    ("کاملاً مخالفم", "مخالفم", "نه موافقم نه مخالف", "موافقم", "کاملاً موافقم"),
)
