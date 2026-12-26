# Attendance (টেস্ট সংস্করণ)

## ল্যাপটপে চালানো
    pip install -r requirements.txt
    python app.py
ব্রাউজারে http://localhost:5000 খুলুন।

## Render-এ ডিপ্লয়
1. New > Postgres তৈরি করুন, তার Internal Database URL কপি করুন।
2. New > Web Service > এই GitHub রিপো বেছে নিন। Language: Python 3
3. Build Command: `pip install -r requirements.txt && python -c "import app; app.models()"`
4. Start Command: `gunicorn app:app --workers 1 --threads 4 --timeout 120`
5. Environment Variables:
   - `DATABASE_URL` = কপি করা URL
   - `ADMIN_PASSWORD` = আপনার বেছে নেওয়া শক্ত পাসওয়ার্ড (কোডে বা GitHub-এ লিখবেন না)
6. সাইট খুললে লগইন চাইবে: ইউজারনেম যেকোনো কিছু, পাসওয়ার্ড ADMIN_PASSWORD-এরটা।

## মনে রাখবেন
- ছবি সেভ হয় না, তবে মুখের embedding সংবেদনশীল তথ্য। সম্মতি ছাড়া রেজিস্টার করবেন না।
- ছবি/মোবাইল স্ক্রিন দিয়ে ফাঁকি আটকানোর ব্যবস্থা এখনো নেই।
- Render-এর ফ্রি Postgres ৩০ দিন পরে মেয়াদ শেষ হয়।
