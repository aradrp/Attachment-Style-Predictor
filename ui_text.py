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
    "adaptive_intro": ("Each answer helps choose the next question.",
                       "هر پاسخ به انتخاب سؤال بعدی کمک می‌کند."),
    "goal": ("Test length", "طول آزمون"),
    "precise": ("Precise", "دقیق"),
    "quick": ("Quick", "سریع"),
    "precise_help": ("Usually about 13 questions. Continues until both scores have a narrow range.",
                     "معمولاً حدود ۱۳ سؤال. تا وقتی بازهٔ هر دو نمره باریک شود ادامه می‌یابد."),
    "quick_help": ("Usually about 9 questions. Stops once the style is clear, so the scores are rougher.",
                   "معمولاً حدود ۹ سؤال. با روشن شدن سبک متوقف می‌شود و نمره‌ها تقریبی‌ترند."),
    "narrowing": ("Narrowing the score ranges: {p:.0%}", "باریک‌تر شدن بازهٔ نمره‌ها: {p:.0%}"),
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
    "borderline": ("Borderline: {first} or {second}", "مرزی: {first} یا {second}"),
    "uncertain": ("At least one score is close to its cut-off, so the style could change on another day. "
                  "The two scores say more than the label.",
                  "دست‌کم یکی از نمره‌ها به مرز دسته‌بندی نزدیک است و سبک ممکن است در نوبتی دیگر تغییر کند. "
                  "دو نمره از برچسب گویاترند."),
    "likely_range": ("Likely range {lo} to {hi}", "بازهٔ محتمل: {lo} تا {hi}"),
    "percentile": ("**{dim}:** Higher than about {p}% of {group} who took this questionnaire online{span}.", ""),
    "percentile_span": (" (likely range {lo}% to {hi}%)", ""),
    "everyone": ("people", ""),
    "aged": ("people aged {band}", ""),
    "age": ("Your age (optional, 13 to 80)", ""),
    "age_help": ("Compares you with your own age group. The app does not store it.", ""),
    "careless": ("You gave the same answer to many statements in a row, including some with opposite meanings. "
                 "If you were going quickly, consider starting over.",
                 "به چند گزارهٔ پشت سر هم، از جمله گزاره‌هایی با معنای مخالف، پاسخ یکسان داده‌اید. "
                 "اگر با عجله پاسخ داده‌اید، بهتر است دوباره شروع کنید."),
    "card_heading": ("Save this result or compare it with an earlier one", "ذخیرهٔ نتیجه یا مقایسه با نتیجهٔ قبلی"),
    "card_intro": ("The file has your scores and the date, not your answers. The app keeps no copy. "
                   "Upload it here after your next test to see what changed.",
                   "این فایل نمره‌ها و تاریخ را دارد، نه پاسخ‌هایتان را. برنامه نسخه‌ای نگه نمی‌دارد. "
                   "بعد از آزمون بعدی همین‌جا بارگذاری‌اش کنید تا تغییرها را ببینید."),
    "card_download": ("Download my result", "دانلود نتیجهٔ من"),
    "card_upload": ("Earlier result file", "فایل نتیجهٔ قبلی"),
    "card_title": ("My attachment scores", "نمره‌های دلبستگی من"),
    "card_general": ("Close relationships", "رابطه‌های نزدیک"),
    "card_note": ("Scores run from 1 to 5. Research and educational use only, not a diagnosis. "
                  "Keep this file to compare with a later result.",
                  "نمره‌ها از ۱ تا ۵ هستند. فقط برای کاربرد پژوهشی و آموزشی است و تشخیص نیست. "
                  "این فایل را برای مقایسه با نتیجهٔ بعدی نگه دارید."),
    "card_bad_file": ("This file could not be read as a saved result. Choose the HTML file you downloaded here.",
                      "این فایل به‌عنوان نتیجهٔ ذخیره‌شده خوانده نشد. فایل HTML دانلودشده از همین برنامه را انتخاب کنید."),
    "card_mismatch": ("That result comes from a different questionnaire, language or relationship, "
                      "so it cannot be compared with this one.",
                      "آن نتیجه از پرسش‌نامه، زبان یا رابطهٔ دیگری است و با این نتیجه قابل مقایسه نیست."),
    "card_since": ("Change since {day}", "تغییر از تاریخ {day}"),
    "before": ("Before", "قبل"),
    "after": ("Now", "اکنون"),
    "change": ("Change", "تغییر"),
    "score_name": ("Score", "نمره"),
    "within_noise": ("**{dim}:** A change this size can be normal measurement noise. A real change is possible too.", ""),
    "beyond_noise": ("**{dim}:** The change is larger than normal measurement noise.", ""),
    "no_verdict": ("There is no measurement-error estimate for this version, so small changes may mean nothing.",
                   "برای این نسخه برآوردی از خطای اندازه‌گیری نداریم، پس تغییرهای کوچک ممکن است معنایی نداشته باشند."),
    "ecr_rs": ("Relationship map (ECR-RS)", "نقشهٔ رابطه‌ها (ECR-RS)"),
    "rs_intro": ("Nine statements for each relationship you choose. Skip any that do not apply to you.",
                 "برای هر رابطه‌ای که انتخاب کنید نُه گزاره می‌بینید. رابطه‌هایی را که به شما مربوط نیستند انتخاب نکنید."),
    "rs_choose": ("Relationships", "رابطه‌ها"),
    "rs_prompt": ("Choose at least one relationship to begin.", "برای شروع دست‌کم یک رابطه را انتخاب کنید."),
    "rs_submit": ("Show my map", "نمایش نقشه"),
    "rs_result": ("Your relationship map", "نقشهٔ رابطه‌های شما"),
    "rs_target": ("Relationship", "رابطه"),
    "rs_explanation": ("Lower scores mean feeling more secure in that relationship. Scores run from 1 to 5. "
                       "There is no reference sample here for this questionnaire, so it gives no style or percentile.",
                       "نمرهٔ کمتر یعنی احساس امنیت بیشتر در آن رابطه. نمره‌ها از ۱ تا ۵ هستند. "
                       "برای این پرسش‌نامه نمونهٔ مرجع نداریم، پس سبک یا صدک گزارش نمی‌شود."),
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
