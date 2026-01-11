# 🕵️ OSINT Profiler

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-In_Development-yellow?style=for-the-badge)
![AI Powered](https://img.shields.io/badge/AI-Powered-blueviolet?style=for-the-badge&logo=openai&logoColor=white)
![Educational](https://img.shields.io/badge/Purpose-Educational-orange?style=for-the-badge)

**AI-Powered OSINT Data Collection & Password Pattern Analysis Tool**

Açık kaynak istihbarat (OSINT) tekniklerini kullanarak hedef hakkında bilgi toplayan ve bu bilgilerden olası şifre pattern'lerini analiz eden bir güvenlik farkındalık aracı.

---

## ⚠️ Yasal Uyarı

> **ÖNEMLİ:** Bu araç **YALNIZCA eğitim amaçlı** geliştirilmiştir.

### ✅ Yasal Kullanım
- Kendi hesaplarınızı test etmek
- Yazılı izin alınmış penetrasyon testleri
- CTF yarışmaları ve lab ortamları
- Güvenlik farkındalık eğitimleri

### ❌ Yasadışı Kullanım
- Başkalarının hesaplarına izinsiz erişim girişimi
- İzinsiz kişisel veri toplama
- Sosyal mühendislik saldırıları

**Bu aracın kötüye kullanımından kullanıcı sorumludur. Geliştirici hiçbir sorumluluk kabul etmez.**

---

## 🎯 Projenin Amacı

Bu proje, insanların **şifrelerini nasıl oluşturduğunu** ve bu şifrelerin **neden zayıf olduğunu** göstermek için tasarlanmıştır. 

Çoğu kişi şifrelerini kişisel bilgilerinden (doğum tarihi, evcil hayvan adı, favori takım vb.) türetir. Bu araç, bu zayıflığı görselleştirerek güvenlik farkındalığı oluşturmayı hedefler.

| Gerçek | İstatistik |
|--------|------------|
| 🔓 Zayıf Şifre Oranı | %81 veri ihlali zayıf şifrelerden |
| 📅 En Yaygın Pattern | İsim + Doğum Yılı |
| ⏱️ Kırılma Süresi | Tahmin edilebilir şifreler < 1 saat |

---

## ✨ Özellikler

### 🔍 OSINT Collection
- Username enumeration (400+ platform)
- Sosyal medya profil analizi
- Public data aggregation
- Email pattern discovery
- Domain/Company OSINT

### 🤖 AI Analysis
- Kişisel bilgi extraction
- İlişki haritası oluşturma
- Pattern recognition
- Bağlamsal analiz

### 🔐 Password Intelligence
- Olası şifre pattern'leri oluşturma
- Kombinasyon algoritmaları
- Zayıflık skoru hesaplama
- Güvenlik önerileri

### 📊 Reporting
- Detaylı profil raporu
- Risk değerlendirmesi
- Güvenlik tavsiyeleri
- Export (JSON/PDF)

---

## 📦 Kurulum

### Gereksinimler

- Python 3.11 veya üzeri
- pip paket yöneticisi
- İnternet bağlantısı

### Hızlı Başlangıç

```bash
# Repository'yi klonla
git clone https://github.com/cyb3rkan/osint-profiler.git
cd osint-profiler

# Virtual environment oluştur
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Bağımlılıkları yükle
pip install -r requirements.txt

# Konfigürasyonu ayarla
cp .env.example .env
```

---

## 🚀 Kullanım

### Kendi Hesabını Test Et

```bash
# Kullanıcı adı araştırması
python osint_profiler.py --username johndoe --self-test

# Ek bilgilerle analiz
python osint_profiler.py --username johndoe \
    --name "John Doe" \
    --birthdate "1990-05-15" \
    --self-test

# Şifre pattern raporu oluştur
python osint_profiler.py --username johndoe --password-analysis --self-test

# JSON formatında export
python osint_profiler.py --username johndoe --output json --self-test
```

### Python API

```python
from osint_profiler import OSINTProfiler

# Profiler'ı başlat
profiler = OSINTProfiler()

# Kullanıcı adı analizi (sadece kendi hesabın için!)
result = profiler.analyze(
    username="johndoe",
    additional_info={
        "name": "John Doe",
        "birthdate": "1990-05-15",
        "location": "Istanbul"
    }
)

# Sonuçları görüntüle
print(result.platforms_found)      # Bulunan platformlar
print(result.collected_info)       # Toplanan bilgiler
print(result.password_patterns)    # Olası şifre pattern'leri
print(result.security_score)       # Güvenlik skoru (0-100)
print(result.recommendations)      # Güvenlik önerileri
```

### Örnek Çıktı

```
╔══════════════════════════════════════════════════════════════════╗
║              🕵️ OSINT PROFILER - SECURITY ANALYSIS               ║
╠══════════════════════════════════════════════════════════════════╣
║  Target: johndoe (SELF-TEST MODE)                                ║
║  Analysis Date: 2024-01-15                                       ║
╠══════════════════════════════════════════════════════════════════╣
║                                                                  ║
║  📊 DISCOVERED INFORMATION                                       ║
║  • Full Name: John Doe                                           ║
║  • Location: Istanbul, Turkey                                    ║
║  • Birth Year: 1990 (estimated)                                  ║
║  • Email Pattern: johndoe@gmail.com                              ║
║  • Found on: Twitter, GitHub, LinkedIn, Instagram                ║
║  • Interests: Photography, Football (Fenerbahçe), Coding         ║
║                                                                  ║
╠══════════════════════════════════════════════════════════════════╣
║  🔐 PASSWORD VULNERABILITY ANALYSIS                              ║
║                                                                  ║
║  ⚠️  Risk Score: 7/10 (HIGH)                                     ║
║                                                                  ║
║  Olası Şifre Pattern'leri:                                       ║
║  • johndoe1990          (isim + doğum yılı)                      ║
║  • John.1990            (isim + nokta + yıl)                     ║
║  • Fenerbahce1907       (takım + kuruluş yılı)                   ║
║  • johndoe!             (kullanıcı adı + özel karakter)          ║
║  • Istanbul90           (şehir + yıl)                            ║
║  • ... ve 847 kombinasyon daha                                   ║
║                                                                  ║
╠══════════════════════════════════════════════════════════════════╣
║  💡 SECURITY RECOMMENDATIONS                                     ║
║                                                                  ║
║  • Kişisel bilgilerden türetilmiş şifreler kullanmayın           ║
║  • En az 16 karakter uzunluğunda şifreler tercih edin            ║
║  • Password manager kullanmayı düşünün                           ║
║  • Her hesap için benzersiz şifre kullanın                       ║
║  • İki faktörlü doğrulama (2FA) aktifleştirin                    ║
║                                                                  ║
╚══════════════════════════════════════════════════════════════════╝
```

---

## 🔧 Desteklenen Platformlar

OSINT Profiler şu platformlarda kullanıcı adı araması yapabilir:

| Kategori | Platformlar |
|----------|-------------|
| 💼 Profesyonel | LinkedIn, GitHub, GitLab, Stack Overflow |
| 📱 Sosyal Medya | Twitter/X, Instagram, Facebook, TikTok |
| 🎮 Gaming | Steam, Discord, Twitch, Xbox Live |
| 📧 Email | Gmail, Outlook, Yahoo |
| 🌐 Diğer | Reddit, Medium, Pinterest, Spotify |

**Toplam: 400+ platform**

---

## 📁 Proje Yapısı

```
osint-profiler/
├── src/
│   ├── __init__.py
│   ├── collector.py       # OSINT veri toplama
│   ├── analyzer.py        # AI analiz modülü
│   ├── password_gen.py    # Şifre pattern oluşturucu
│   ├── reporter.py        # Raporlama
│   └── modules/
│       ├── username_enum.py
│       ├── social_media.py
│       └── public_records.py
├── wordlists/             # Pattern şablonları
│   ├── common_patterns.txt
│   └── turkish_patterns.txt
├── tests/
│   ├── test_collector.py
│   └── test_analyzer.py
├── osint_profiler.py      # CLI entry point
├── requirements.txt
├── .env.example
└── README.md
```

---

## 🛣️ Yol Haritası

- [x] Username enumeration (Sherlock integration)
- [ ] Social media scraping
- [ ] AI-powered data extraction
- [ ] Password pattern generator
- [ ] Risk scoring algorithm
- [ ] PDF report generation
- [ ] Web interface (Streamlit)
- [ ] API endpoint
- [ ] Docker container

---

## 🔬 Benzer Araçlar ve İlham Kaynakları

Bu proje aşağıdaki açık kaynak araçlardan ilham almıştır:

| Araç | Açıklama | Link |
|------|----------|------|
| Sherlock | Username enumeration | [GitHub](https://github.com/sherlock-project/sherlock) |
| CUPP | Password profiling | [GitHub](https://github.com/Mebus/cupp) |
| theHarvester | OSINT gathering | [GitHub](https://github.com/laramies/theHarvester) |
| Maltego | OSINT visualization | [maltego.com](https://www.maltego.com/) |

---

## 🤝 Katkıda Bulunma

Katkılarınız memnuniyetle karşılanır! Lütfen etik kullanım kurallarına uygun geliştirmeler yapın.

```bash
# Fork'layın ve klonlayın
git clone https://github.com/YOUR_USERNAME/osint-profiler.git

# Feature branch oluşturun
git checkout -b feature/amazing-feature

# Değişikliklerinizi commit edin
git commit -m 'feat: add amazing feature'

# Branch'i push edin
git push origin feature/amazing-feature

# Pull Request açın
```

---

## 📜 Lisans

Bu proje MIT lisansı altında lisanslanmıştır. Detaylar için [LICENSE](LICENSE) dosyasına bakın.

---

## 📫 İletişim

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/erkansahin23/)
[![Email](https://img.shields.io/badge/Email-D14836?style=for-the-badge&logo=gmail&logoColor=white)](mailto:sahinerkan2312@gmail.com)
[![GitHub](https://img.shields.io/badge/GitHub-100000?style=for-the-badge&logo=github&logoColor=white)](https://github.com/cyb3rkan)

---

**⭐ Bu projeyi beğendiyseniz yıldız vermeyi unutmayın!**

---

## 🙏 Teşekkürler

Bu araç, güvenlik farkındalığı oluşturmak amacıyla geliştirilmiştir. Lütfen sorumlu kullanın ve başkalarının gizliliğine saygı gösterin.
