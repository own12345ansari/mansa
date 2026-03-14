"""
mansa_dashboard.py  —  MANSA · Gold Intelligence Platform  v3
==============================================================
Fixes in this version:
  · Default theme is Islamic & Arab Civilization
  · Theme switching is fully reliable (CSS always matches active theme)
  · Multi-language: Arabic (primary), English, French, Turkish, Urdu
  · Language selector in sidebar; all UI labels switch
  · AI Predictions fully rebuilt:
      - Uses last real row from training data as feature input
      - Prophet predicts next trading day properly
      - Prediction date shown (tomorrow)
      - Best model highlighted (highest R²)
      - Selector to switch between models
      - Output in multiple units (oz, gram, kg, tola) × multiple currencies
  · Dashboard direct values: every live number shown explicitly
  · Navigation: sidebar radio always drives page, no stale state

Run:
    streamlit run mansa_dashboard.py
"""

import os, datetime, time, warnings
import streamlit.components.v1
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import yfinance as yf
import streamlit as st
warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="مانسا · ذكاء الذهب",
    page_icon="☽",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Anthropic API key ──────────────────────────────────────────────────────────
# Priority: st.secrets["ANTHROPIC_API_KEY"] → env var → session state (user input)
def get_api_key():
    # 1. Streamlit secrets (add to .streamlit/secrets.toml)
    try:
        return st.secrets["ANTHROPIC_API_KEY"]
    except Exception:
        pass
    # 2. Environment variable
    k = os.environ.get("ANTHROPIC_API_KEY", "")
    if k:
        return k
    # 3. Session state (entered by user in sidebar)
    return st.session_state.get("_api_key", "")

# ═══════════════════════════════════════════════════════════════════════════════
# LANGUAGE STRINGS
# ═══════════════════════════════════════════════════════════════════════════════
LANGS = {
    "العربية 🇸🇦": {
        "dir": "rtl",
        "app_name": "مانسا",
        "tagline": "ذكاء أسعار الذهب",
        "nav_dashboard": "🏠  لوحة التحكم",
        "nav_markets":   "🌍  الأسواق",
        "nav_charts":    "📈  الرسوم البيانية",
        "nav_simulator": "🔭  المحاكي",
        "nav_predictions":"🤖  توقعات الذكاء الاصطناعي",
        "nav_data":      "📂  مستكشف البيانات",
        "nav_advisor":   "💬  مستشار الذهب الذكي",
        "nav_settings":  "⚙️  الإعدادات",

        "nav_game":   "🎮  لعبة مانسا",
        "nav_about":  "🏛️  عن مانسا",        "live": "مباشر",
        "not_financial": "ليس نصيحة مالية",
        "quick_settings": "إعدادات سريعة",
        "weight_unit": "وحدة الوزن",
        "purity": "عيار الذهب",
        "theme": "المظهر",
        "auto_refresh": "تحديث تلقائي (60 ث)",
        "primary_market": "السوق الرئيسي",
        "gold_intelligence": "منصة ذكاء الذهب",
        "real_time": "أسعار مباشرة · الأسواق العربية والعالمية",
        "spot_price": "السعر الفوري العالمي",
        "key_stats": "إحصائيات الذهب الرئيسية",
        "wk52_high": "أعلى سعر 52 أسبوع",
        "wk52_low": "أدنى سعر 52 أسبوع",
        "wk52_avg": "متوسط 52 أسبوع",
        "ytd_return": "العائد منذ بداية العام",
        "gold_silver": "نسبة ذهب/فضة",
        "gold_oil": "نسبة ذهب/نفط",
        "market_overview": "نظرة عامة على السوق",
        "stocks_indices": "الأسهم والمؤشرات",
        "all_purities": "جميع العيارات",
        "prediction_date": "تاريخ التوقع",
        "tomorrow": "غد",
        "best_model": "أفضل نموذج",
        "algo_predictions": "توقعات الخوارزميات",
        "consensus": "التوافق",
        "model_high": "أعلى توقع",
        "model_low": "أدنى توقع",
        "spread": "الفارق",
        "vs_spot": "مقابل السعر الحالي",
        "pred_multi_unit": "التوقع بعدة وحدات وعملات",
        "no_models": "لم يتم العثور على نماذج. الرجاء تشغيل train_models.py أولاً",
        "r2_scores": "دقة النماذج · معامل R²",
        "prophet_forecast": "توقع Prophet للأيام الـ 30 القادمة",
        "select_model": "اختر النموذج",
        "disclaimer": "تنبيه: هذه المعلومات للأغراض التعليمية فقط وليست نصيحة مالية.",
        "arab_markets": "الأسواق العربية",
        "intl_markets": "الأسواق الدولية",
        "purity_matrix": "مصفوفة العيارات والأسواق",
        "data_explorer": "مستكشف البيانات",
        "training_data": "بيانات التدريب المستخدمة لبناء النماذج",
        "total_rows": "إجمالي الصفوف",
        "features": "المؤشرات",
        "from_date": "من",
        "to_date": "إلى",
        "filter_year": "تصفية بالسنة",
        "columns_display": "الأعمدة المعروضة",
        "rows_show": "عدد الصفوف",
        "feat_desc": "وصف المؤشرات",
        "gold_history": "تاريخ أسعار الذهب",
        "trading_advisor": "مستشار التداول",
        "live_signals": "إشارات مباشرة",
        "price_levels": "مستويات الأسعار",
        "trade_setup": "إعداد الصفقة",
        "personalised_advice": "نصائح مخصصة",
        "golden_rules": "القواعد الذهبية العشر للتداول",
        "macro_env": "البيئة الاقتصادية الكلية للذهب",
        "overall_signal": "الإشارة الإجمالية للسوق",
        "bullish": "صاعد",
        "bearish": "هابط",
        "neutral": "محايد",
        "support": "دعم",
        "resistance": "مقاومة",
        "entry": "نقطة الدخول",
        "stop_loss": "وقف الخسارة",
        "take_profit": "جني الأرباح",
        "settings": "الإعدادات",
        "design_theme": "سمة التصميم",
        "display_prefs": "تفضيلات العرض",
        "show_purity_table": "عرض جدول العيارات في لوحة التحكم",
        "default_period": "الفترة الزمنية الافتراضية للرسم",
        "active_markets": "الأسواق النشطة",
        "active_stocks": "الأسهم والمؤشرات النشطة",
        "conversion_ref": "مرجع تحويل الوحدات والعيارات",
        "not_found_data": "لم يتم العثور على بيانات التدريب.",
        "profile": "ملف التاجر",
        "profile_opts": ["مبتدئ 🌱", "متوسط 📊", "متقدم ⚡", "مستثمر طويل الأجل 🏛️"],
        "chatbot_title": "💬  مستشار الذهب الذكي",
        "chatbot_sub": "اسألني أي شيء عن تداول الذهب · مدعوم بالذكاء الاصطناعي",
        "chatbot_placeholder": "اكتب سؤالك هنا... مثل: هل يجب أن أشتري الذهب الآن؟",
        "chatbot_send": "إرسال",
        "chatbot_clear": "مسح المحادثة",
        "chatbot_thinking": "جاري التفكير...",
        "chatbot_welcome": "مرحباً! أنا مستشار الذهب الذكي. يمكنني مساعدتك في: متى تشتري/تبيع الذهب، تحليل الأسعار، استراتيجيات التداول، وكل ما يتعلق بسوق الذهب. اسألني!",
        "chatbot_error": "عذراً، حدث خطأ. يرجى المحاولة مرة أخرى.",
        "models_demo_note": "⚠️ نماذج AI غير موجودة. يتم عرض توقعات تجريبية بناءً على بيانات التدريب.",
        "no_csv": "لم يتم العثور على ملف البيانات.",
        "indicators": "مؤشرات",
        "period": "الفترة",
        "chart_type": "نوع الرسم",
    },
    "English 🇬🇧": {
        "dir": "ltr",
        "app_name": "MANSA",
        "tagline": "Gold Intelligence",
        "nav_dashboard": "🏠  Dashboard",
        "nav_markets":   "🌍  Markets",
        "nav_charts":    "📈  Charts & Analysis",
        "nav_simulator": "🔭  Simulator",
        "nav_predictions":"🤖  AI Predictions",
        "nav_data":      "📂  Data Explorer",
        "nav_advisor":   "💬  AI Gold Advisor",
        "nav_settings":  "⚙️  Settings",

        "nav_game":   "🎮  Mansa Game",
        "nav_about":  "🏛️  About Mansa",        "live": "Live",
        "not_financial": "Not financial advice",
        "quick_settings": "Quick Settings",
        "weight_unit": "Weight Unit",
        "purity": "Gold Purity",
        "theme": "Design Theme",
        "auto_refresh": "Auto-refresh (60s)",
        "primary_market": "Primary Market",
        "gold_intelligence": "Gold Intelligence Platform",
        "real_time": "Real-time · Arab & global markets",
        "spot_price": "Global Spot Price",
        "key_stats": "Gold Key Statistics",
        "wk52_high": "52W High",
        "wk52_low": "52W Low",
        "wk52_avg": "52W Average",
        "ytd_return": "YTD Return",
        "gold_silver": "Gold/Silver Ratio",
        "gold_oil": "Gold/Oil Ratio",
        "market_overview": "Market Overview",
        "stocks_indices": "Stocks & Indices",
        "all_purities": "All Purities",
        "prediction_date": "Prediction Date",
        "tomorrow": "Tomorrow",
        "best_model": "Best Model",
        "algo_predictions": "Algorithm Predictions",
        "consensus": "Consensus",
        "model_high": "Model High",
        "model_low": "Model Low",
        "spread": "Spread",
        "vs_spot": "vs Spot",
        "pred_multi_unit": "Prediction in Multiple Units & Currencies",
        "no_models": "No models found. Run train_models.py first.",
        "r2_scores": "Model Accuracy · R² Scores",
        "prophet_forecast": "Prophet 30-Day Forecast",
        "select_model": "Select Model",
        "disclaimer": "Disclaimer: For educational purposes only. Not financial advice.",
        "arab_markets": "Arab Markets",
        "intl_markets": "International Markets",
        "purity_matrix": "Full Purity × Market Matrix",
        "data_explorer": "Data Explorer",
        "training_data": "Training dataset used to build prediction models",
        "total_rows": "Total Rows",
        "features": "Features",
        "from_date": "From",
        "to_date": "To",
        "filter_year": "Filter by year",
        "columns_display": "Columns to display",
        "rows_show": "Rows to show",
        "feat_desc": "Feature Descriptions",
        "gold_history": "Gold Price History",
        "trading_advisor": "Trading Advisor",
        "live_signals": "Live Technical Signals",
        "price_levels": "Key Price Levels",
        "trade_setup": "Trade Setup",
        "personalised_advice": "Personalised Advice",
        "golden_rules": "The 10 Golden Rules of Gold Trading",
        "macro_env": "Current Macro Environment",
        "overall_signal": "Overall Market Signal",
        "bullish": "Bullish",
        "bearish": "Bearish",
        "neutral": "Neutral",
        "support": "Support",
        "resistance": "Resistance",
        "entry": "Entry",
        "stop_loss": "Stop Loss",
        "take_profit": "Take Profit",
        "settings": "Settings",
        "design_theme": "Design Theme",
        "display_prefs": "Display Preferences",
        "show_purity_table": "Show purity table on Dashboard",
        "default_period": "Default Chart Period",
        "active_markets": "Active Markets",
        "active_stocks": "Active Stocks & Indices",
        "conversion_ref": "Unit × Purity Conversion Reference",
        "not_found_data": "Training data not found.",
        "profile": "Trader Profile",
        "profile_opts": ["Beginner 🌱", "Intermediate 📊", "Advanced ⚡", "Long-Term Investor 🏛️"],
        "chatbot_title": "💬  AI Gold Advisor Chat",
        "chatbot_sub": "Ask me anything about gold trading · Powered by AI",
        "chatbot_placeholder": "Type your question... e.g. Should I buy gold now?",
        "chatbot_send": "Send",
        "chatbot_clear": "Clear Chat",
        "chatbot_thinking": "Thinking...",
        "chatbot_welcome": "Hello! I'm your AI Gold Advisor. I can help with: when to buy/sell gold, price analysis, trading strategies, market signals, and anything gold-related. Ask me anything!",
        "chatbot_error": "Sorry, an error occurred. Please try again.",
        "models_demo_note": "⚠️ AI models not found. Showing demo predictions based on training data statistics.",
        "no_csv": "Data file not found.",
        "indicators": "Indicators",
        "period": "Period",
        "chart_type": "Chart Type",
    },
    "Français 🇫🇷": {
        "dir": "ltr",
        "app_name": "MANSA",
        "tagline": "Intelligence Or",
        "nav_dashboard": "🏠  Tableau de bord",
        "nav_markets":   "🌍  Marchés",
        "nav_charts":    "📈  Graphiques",
        "nav_simulator": "🔭  Simulateur",
        "nav_predictions":"🤖  Prédictions IA",
        "nav_data":      "📂  Explorateur de données",
        "nav_advisor":   "💬  Conseiller Or IA",
        "nav_settings":  "⚙️  Paramètres",

        "nav_game":   "🎮  Jeu Mansa",
        "nav_about":  "🏛️  À propos de Mansa",        "live": "En direct",
        "not_financial": "Pas un conseil financier",
        "quick_settings": "Paramètres rapides",
        "weight_unit": "Unité de poids",
        "purity": "Pureté de l'or",
        "theme": "Thème",
        "auto_refresh": "Actualisation auto (60s)",
        "primary_market": "Marché principal",
        "gold_intelligence": "Plateforme Intelligence Or",
        "real_time": "Temps réel · Marchés arabes & mondiaux",
        "spot_price": "Prix spot mondial",
        "key_stats": "Statistiques clés de l'or",
        "wk52_high": "Plus haut 52 sem.",
        "wk52_low": "Plus bas 52 sem.",
        "wk52_avg": "Moyenne 52 sem.",
        "ytd_return": "Rendement YTD",
        "gold_silver": "Ratio Or/Argent",
        "gold_oil": "Ratio Or/Pétrole",
        "market_overview": "Vue d'ensemble du marché",
        "stocks_indices": "Actions & Indices",
        "all_purities": "Toutes les puretés",
        "prediction_date": "Date de prédiction",
        "tomorrow": "Demain",
        "best_model": "Meilleur modèle",
        "algo_predictions": "Prédictions algorithmiques",
        "consensus": "Consensus",
        "model_high": "Prédiction haute",
        "model_low": "Prédiction basse",
        "spread": "Écart",
        "vs_spot": "vs spot",
        "pred_multi_unit": "Prédiction en plusieurs unités et devises",
        "no_models": "Aucun modèle trouvé. Lancez train_models.py.",
        "r2_scores": "Précision des modèles · R²",
        "prophet_forecast": "Prévision Prophet 30 jours",
        "select_model": "Choisir un modèle",
        "disclaimer": "Avertissement : à titre éducatif uniquement. Pas un conseil financier.",
        "arab_markets": "Marchés arabes",
        "intl_markets": "Marchés internationaux",
        "purity_matrix": "Matrice pureté × marché",
        "data_explorer": "Explorateur de données",
        "training_data": "Données d'entraînement utilisées pour les modèles",
        "total_rows": "Nombre de lignes",
        "features": "Variables",
        "from_date": "De",
        "to_date": "À",
        "filter_year": "Filtrer par année",
        "columns_display": "Colonnes à afficher",
        "rows_show": "Lignes à afficher",
        "feat_desc": "Description des variables",
        "gold_history": "Historique du prix de l'or",
        "trading_advisor": "Conseiller de trading",
        "live_signals": "Signaux techniques en direct",
        "price_levels": "Niveaux de prix clés",
        "trade_setup": "Configuration de la transaction",
        "personalised_advice": "Conseils personnalisés",
        "golden_rules": "Les 10 règles d'or du trading",
        "macro_env": "Environnement macro actuel",
        "overall_signal": "Signal global du marché",
        "bullish": "Haussier",
        "bearish": "Baissier",
        "neutral": "Neutre",
        "support": "Support",
        "resistance": "Résistance",
        "entry": "Entrée",
        "stop_loss": "Stop loss",
        "take_profit": "Take profit",
        "settings": "Paramètres",
        "design_theme": "Thème de conception",
        "display_prefs": "Préférences d'affichage",
        "show_purity_table": "Afficher tableau de pureté",
        "default_period": "Période graphique par défaut",
        "active_markets": "Marchés actifs",
        "active_stocks": "Actions & indices actifs",
        "conversion_ref": "Référence de conversion unité × pureté",
        "not_found_data": "Données d'entraînement introuvables.",
        "profile": "Profil du trader",
        "profile_opts": ["Débutant 🌱", "Intermédiaire 📊", "Avancé ⚡", "Investisseur long terme 🏛️"],
        "chatbot_title": "💬  Conseiller Or IA",
        "chatbot_sub": "Posez-moi n'importe quelle question sur le trading de l'or · Propulsé par IA",
        "chatbot_placeholder": "Tapez votre question... ex: Devrais-je acheter de l'or maintenant?",
        "chatbot_send": "Envoyer",
        "chatbot_clear": "Effacer",
        "chatbot_thinking": "Réflexion...",
        "chatbot_welcome": "Bonjour! Je suis votre conseiller or IA. Demandez-moi n'importe quoi sur l'or!",
        "chatbot_error": "Erreur. Veuillez réessayer.",
        "models_demo_note": "⚠️ Modèles IA introuvables. Prédictions de démonstration affichées.",
        "no_csv": "Fichier de données introuvable.",
        "indicators": "Indicateurs",
        "period": "Période",
        "chart_type": "Type de graphique",
    },
    "Türkçe 🇹🇷": {
        "dir": "ltr",
        "app_name": "MANSA",
        "tagline": "Altın Zekası",
        "nav_dashboard": "🏠  Panel",
        "nav_markets":   "🌍  Piyasalar",
        "nav_charts":    "📈  Grafikler",
        "nav_simulator": "🔭  Simülatör",
        "nav_predictions":"🤖  YZ Tahminleri",
        "nav_data":      "📂  Veri Gezgini",
        "nav_advisor":   "💬  YZ Altın Danışmanı",
        "nav_settings":  "⚙️  Ayarlar",

        "nav_game":   "🎮  Mansa Oyunu",
        "nav_about":  "🏛️  Mansa Hakkında",        "live": "Canlı",
        "not_financial": "Finansal tavsiye değil",
        "quick_settings": "Hızlı Ayarlar",
        "weight_unit": "Ağırlık Birimi",
        "purity": "Altın Saflığı",
        "theme": "Tema",
        "auto_refresh": "Otomatik yenile (60s)",
        "primary_market": "Ana Piyasa",
        "gold_intelligence": "Altın Zekâ Platformu",
        "real_time": "Canlı · Arap & küresel piyasalar",
        "spot_price": "Global Spot Fiyatı",
        "key_stats": "Temel Altın İstatistikleri",
        "wk52_high": "52H En Yüksek",
        "wk52_low": "52H En Düşük",
        "wk52_avg": "52H Ortalama",
        "ytd_return": "YTD Getiri",
        "gold_silver": "Altın/Gümüş Oranı",
        "gold_oil": "Altın/Petrol Oranı",
        "market_overview": "Piyasa Genel Bakış",
        "stocks_indices": "Hisse & Endeksler",
        "all_purities": "Tüm Saflıklar",
        "prediction_date": "Tahmin Tarihi",
        "tomorrow": "Yarın",
        "best_model": "En İyi Model",
        "algo_predictions": "Algoritma Tahminleri",
        "consensus": "Konsensüs",
        "model_high": "Model Yüksek",
        "model_low": "Model Düşük",
        "spread": "Fark",
        "vs_spot": "spot'a karşı",
        "pred_multi_unit": "Çoklu Birim & Para Birimi Tahmini",
        "no_models": "Model bulunamadı. Önce train_models.py çalıştırın.",
        "r2_scores": "Model Doğruluğu · R²",
        "prophet_forecast": "Prophet 30 Günlük Tahmin",
        "select_model": "Model Seç",
        "disclaimer": "Uyarı: Yalnızca eğitim amaçlıdır. Finansal tavsiye değildir.",
        "arab_markets": "Arap Piyasaları",
        "intl_markets": "Uluslararası Piyasalar",
        "purity_matrix": "Saflık × Piyasa Matrisi",
        "data_explorer": "Veri Gezgini",
        "training_data": "Model eğitiminde kullanılan veri seti",
        "total_rows": "Toplam Satır",
        "features": "Değişkenler",
        "from_date": "Başlangıç",
        "to_date": "Bitiş",
        "filter_year": "Yıla Göre Filtrele",
        "columns_display": "Gösterilecek Sütunlar",
        "rows_show": "Gösterilecek Satır Sayısı",
        "feat_desc": "Değişken Açıklamaları",
        "gold_history": "Altın Fiyat Geçmişi",
        "trading_advisor": "İşlem Danışmanı",
        "live_signals": "Canlı Teknik Sinyaller",
        "price_levels": "Temel Fiyat Seviyeleri",
        "trade_setup": "İşlem Kurulumu",
        "personalised_advice": "Kişiselleştirilmiş Tavsiyeler",
        "golden_rules": "Altın Ticaretinin 10 Altın Kuralı",
        "macro_env": "Mevcut Makro Ortam",
        "overall_signal": "Genel Piyasa Sinyali",
        "bullish": "Yükseliş",
        "bearish": "Düşüş",
        "neutral": "Nötr",
        "support": "Destek",
        "resistance": "Direnç",
        "entry": "Giriş",
        "stop_loss": "Stop Loss",
        "take_profit": "Kâr Al",
        "settings": "Ayarlar",
        "design_theme": "Tasarım Teması",
        "display_prefs": "Görüntüleme Tercihleri",
        "show_purity_table": "Panelde saflık tablosunu göster",
        "default_period": "Varsayılan Grafik Dönemi",
        "active_markets": "Aktif Piyasalar",
        "active_stocks": "Aktif Hisse & Endeksler",
        "conversion_ref": "Birim × Saflık Dönüşüm Referansı",
        "not_found_data": "Eğitim verisi bulunamadı.",
        "profile": "Trader Profili",
        "profile_opts": ["Başlangıç 🌱", "Orta Düzey 📊", "İleri Düzey ⚡", "Uzun Vadeli Yatırımcı 🏛️"],
        "chatbot_title": "💬  YZ Altın Danışmanı",
        "chatbot_sub": "Altın ticareti hakkında her şeyi sorun · YZ destekli",
        "chatbot_placeholder": "Sorunuzu yazın... örn: Şimdi altın almalı mıyım?",
        "chatbot_send": "Gönder",
        "chatbot_clear": "Sohbeti Temizle",
        "chatbot_thinking": "Düşünüyor...",
        "chatbot_welcome": "Merhaba! Ben YZ Altın Danışmanınızım. Altın hakkında her şeyi sorabilirsiniz!",
        "chatbot_error": "Hata oluştu. Lütfen tekrar deneyin.",
        "models_demo_note": "⚠️ YZ modelleri bulunamadı. Demo tahminler gösteriliyor.",
        "no_csv": "Veri dosyası bulunamadı.",
        "indicators": "Göstergeler",
        "period": "Dönem",
        "chart_type": "Grafik Türü",
    },
    "اردو 🇵🇰": {
        "dir": "rtl",
        "app_name": "مانسا",
        "tagline": "سونے کی ذہانت",
        "nav_dashboard": "🏠  ڈیش بورڈ",
        "nav_markets":   "🌍  مارکیٹیں",
        "nav_charts":    "📈  چارٹس",
        "nav_simulator": "🔭  سمیولیٹر",
        "nav_predictions":"🤖  اے آئی پیشگوئی",
        "nav_data":      "📂  ڈیٹا ایکسپلورر",
        "nav_advisor":   "💬  اے آئی گولڈ مشیر",
        "nav_settings":  "⚙️  ترتیبات",

        "nav_game":   "🎮  مانسا گیم",
        "nav_about":  "🏛️  مانسا کے بارے میں",        "live": "لائیو",
        "not_financial": "مالی مشورہ نہیں",
        "quick_settings": "فوری ترتیبات",
        "weight_unit": "وزن کی اکائی",
        "purity": "سونے کا عیار",
        "theme": "ڈیزائن تھیم",
        "auto_refresh": "خودکار تازہ کاری (60 سیکنڈ)",
        "primary_market": "بنیادی مارکیٹ",
        "gold_intelligence": "سونے کی ذہانت پلیٹ فارم",
        "real_time": "ریئل ٹائم · عرب اور عالمی مارکیٹیں",
        "spot_price": "عالمی اسپاٹ قیمت",
        "key_stats": "سونے کے اہم اعداد و شمار",
        "wk52_high": "52 ہفتے کی بلند ترین",
        "wk52_low": "52 ہفتے کی کم ترین",
        "wk52_avg": "52 ہفتے کی اوسط",
        "ytd_return": "سال کا منافع",
        "gold_silver": "سونا/چاندی تناسب",
        "gold_oil": "سونا/تیل تناسب",
        "market_overview": "مارکیٹ کا جائزہ",
        "stocks_indices": "اسٹاکس اور انڈیکس",
        "all_purities": "تمام عیار",
        "prediction_date": "پیشگوئی کی تاریخ",
        "tomorrow": "کل",
        "best_model": "بہترین ماڈل",
        "algo_predictions": "الگورتھم پیشگوئیاں",
        "consensus": "اتفاق رائے",
        "model_high": "بلند ترین پیشگوئی",
        "model_low": "کم ترین پیشگوئی",
        "spread": "فرق",
        "vs_spot": "موجودہ قیمت کے مقابلے",
        "pred_multi_unit": "متعدد اکائیوں اور کرنسیوں میں پیشگوئی",
        "no_models": "کوئی ماڈل نہیں ملا۔ پہلے train_models.py چلائیں۔",
        "r2_scores": "ماڈل کی درستگی · R²",
        "prophet_forecast": "Prophet 30 دن کی پیشگوئی",
        "select_model": "ماڈل منتخب کریں",
        "disclaimer": "نوٹ: یہ معلومات صرف تعلیمی مقاصد کے لیے ہے۔ مالی مشورہ نہیں۔",
        "arab_markets": "عرب مارکیٹیں",
        "intl_markets": "بین الاقوامی مارکیٹیں",
        "purity_matrix": "عیار × مارکیٹ میٹرکس",
        "data_explorer": "ڈیٹا ایکسپلورر",
        "training_data": "ماڈل بنانے کے لیے استعمال شدہ ڈیٹا",
        "total_rows": "کل صفیں",
        "features": "خصوصیات",
        "from_date": "سے",
        "to_date": "تک",
        "filter_year": "سال کے مطابق فلٹر کریں",
        "columns_display": "کالم دکھائیں",
        "rows_show": "صفیں دکھائیں",
        "feat_desc": "خصوصیات کی تفصیل",
        "gold_history": "سونے کی قیمتوں کی تاریخ",
        "trading_advisor": "تجارتی مشیر",
        "live_signals": "لائیو تکنیکی اشارے",
        "price_levels": "قیمتوں کی سطحیں",
        "trade_setup": "ٹریڈ سیٹ اپ",
        "personalised_advice": "ذاتی نصیحت",
        "golden_rules": "سونے کی تجارت کے 10 سنہرے اصول",
        "macro_env": "موجودہ میکرو ماحول",
        "overall_signal": "مجموعی مارکیٹ سگنل",
        "bullish": "تیزی",
        "bearish": "مندی",
        "neutral": "غیر جانبدار",
        "support": "سپورٹ",
        "resistance": "مزاحمت",
        "entry": "داخلہ",
        "stop_loss": "اسٹاپ لاس",
        "take_profit": "منافع لیں",
        "settings": "ترتیبات",
        "design_theme": "ڈیزائن تھیم",
        "display_prefs": "ڈسپلے ترجیحات",
        "show_purity_table": "ڈیش بورڈ پر عیار جدول دکھائیں",
        "default_period": "پہلے سے طے شدہ چارٹ کی مدت",
        "active_markets": "فعال مارکیٹیں",
        "active_stocks": "فعال اسٹاکس اور انڈیکس",
        "conversion_ref": "اکائی × عیار تبادلہ حوالہ",
        "not_found_data": "تربیتی ڈیٹا نہیں ملا۔",
        "profile": "تاجر کا پروفائل",
        "profile_opts": ["ابتدائی 🌱", "درمیانی 📊", "اعلی درجے کا ⚡", "طویل مدتی سرمایہ کار 🏛️"],
        "chatbot_title": "💬  اے آئی گولڈ مشیر",
        "chatbot_sub": "سونے کی تجارت کے بارے میں کچھ بھی پوچھیں · اے آئی سے مدد",
        "chatbot_placeholder": "اپنا سوال لکھیں... مثلاً: کیا مجھے ابھی سونا خریدنا چاہیے؟",
        "chatbot_send": "بھیجیں",
        "chatbot_clear": "گفتگو صاف کریں",
        "chatbot_thinking": "سوچ رہا ہے...",
        "chatbot_welcome": "سلام! میں آپ کا اے آئی گولڈ مشیر ہوں۔ سونے کے بارے میں کچھ بھی پوچھیں!",
        "chatbot_error": "خطا ہوئی۔ دوبارہ کوشش کریں۔",
        "models_demo_note": "⚠️ اے آئی ماڈل نہیں ملے۔ ڈیمو پیشگوئیاں دکھائی جا رہی ہیں۔",
        "no_csv": "ڈیٹا فائل نہیں ملی۔",
        "indicators": "اشارے",
        "period": "مدت",
        "chart_type": "چارٹ کی قسم",
    },
}

# ═══════════════════════════════════════════════════════════════════════════════
# THEME DEFINITIONS  — Islamic & Arab is the default
# ═══════════════════════════════════════════════════════════════════════════════
THEMES = {
    "الحضارة الإسلامية ☽": {
        "bg":"#050408","bg2":"#080610","card":"#0D0A18","card2":"#110E20",
        "border":"#251540","border2":"#321C55",
        "gold":"#D4A017","gold_hi":"#F5C842","gold_pale":"#FAE5A0","gold_dark":"#7A5A00",
        "gold_glow":"#D4A01744","text":"#F0E8D5","muted":"#806050","dim":"#4A3828",
        "green":"#5CC86A","red":"#D9534F","blue":"#7DAACC","accent":"#B8860B",
        "brand":"☽","font_h":"Amiri","font_b":"Amiri","font_m":"JetBrains Mono",
        "desc":"الحضارة الإسلامية والعربية",
        "arabesque":"rgba(212,160,23,0.06)",
    },
    "العملة الذهبية القديمة ⬡": {
        "bg":"#080807","bg2":"#0D0C0A","card":"#111109","card2":"#161410",
        "border":"#2C2510","border2":"#3A3018",
        "gold":"#C9960C","gold_hi":"#F2C94C","gold_pale":"#F5DFA0","gold_dark":"#7A5A04",
        "gold_glow":"#C9960C44","text":"#EDE8D8","muted":"#7A7060","dim":"#4A4535",
        "green":"#52B788","red":"#E05C5C","blue":"#6EA8C8","accent":"#C9960C",
        "brand":"⬡","font_h":"Cinzel","font_b":"Cormorant Garamond","font_m":"JetBrains Mono",
        "desc":"العملات الذهبية القديمة",
        "arabesque":"rgba(201,150,12,0.04)",
    },
    "قاعة التداول ◈": {
        "bg":"#050A0F","bg2":"#080F16","card":"#0C1520","card2":"#101C28",
        "border":"#162030","border2":"#1E2E40",
        "gold":"#00C9A7","gold_hi":"#00FFD4","gold_pale":"#A0F0E0","gold_dark":"#007A66",
        "gold_glow":"#00C9A744","text":"#D0ECE8","muted":"#507060","dim":"#304540",
        "green":"#39D98A","red":"#FF4D6D","blue":"#4DA6FF","accent":"#F2C94C",
        "brand":"◈","font_h":"Share Tech Mono","font_b":"IBM Plex Sans","font_m":"Share Tech Mono",
        "desc":"قاعة التداول / بلومبرغ",
        "arabesque":"rgba(0,201,167,0.04)",
    },
}


# ─────────────────────────────────────────────────────────────────────────────
# LOGO SVGs — one per theme, matching the uploaded brand image
# ─────────────────────────────────────────────────────────────────────────────
def get_logo_svg(theme_key, width=180):
    """Return inline SVG logo matching the theme brand image."""

    if "الحضارة الإسلامية" in theme_key:
        # ── Islamic Logo — matches the uploaded image:
        #    Dark shield/badge outline in gold, purple city skyline,
        #    large dome center, two tall minarets with gold spires,
        #    gold crescent moon above dome, scattered stars,
        #    gold diagonal arrow at bottom, MANSA in gold at bottom.
        return f"""<svg width="{width}" height="{int(width*0.85)}" viewBox="0 0 300 255" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="g_bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#2A0A4A"/>
      <stop offset="100%" stop-color="#0A0614"/>
    </linearGradient>
    <linearGradient id="g_shield" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#9B50D0"/>
      <stop offset="50%" stop-color="#7B2FBE"/>
      <stop offset="100%" stop-color="#C9960C"/>
    </linearGradient>
    <linearGradient id="g_dome" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#C080FF"/>
      <stop offset="40%" stop-color="#9B50D0"/>
      <stop offset="100%" stop-color="#5A1E8A"/>
    </linearGradient>
    <linearGradient id="g_body" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#8B40C0"/>
      <stop offset="100%" stop-color="#5A1E8A"/>
    </linearGradient>
    <linearGradient id="g_text" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#FFE066"/>
      <stop offset="50%" stop-color="#F5C842"/>
      <stop offset="100%" stop-color="#C9960C"/>
    </linearGradient>
    <linearGradient id="g_arrow" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#C9960C"/>
      <stop offset="100%" stop-color="#FFE066"/>
    </linearGradient>
    <radialGradient id="g_glow" cx="50%" cy="40%" r="55%">
      <stop offset="0%" stop-color="#D4A0FF" stop-opacity="0.35"/>
      <stop offset="100%" stop-color="#9B50D0" stop-opacity="0"/>
    </radialGradient>
  </defs>

  <!-- ─── SHIELD BACKGROUND ─── -->
  <!-- Outer gold border -->
  <path d="M150 8 L272 44 L272 130 Q272 200 150 248 Q28 200 28 130 L28 44 Z"
        fill="#0A0614" stroke="#C9960C" stroke-width="2.5"/>
  <!-- Inner purple tint -->
  <path d="M150 12 L268 47 L268 130 Q268 196 150 244 Q32 196 32 130 L32 47 Z"
        fill="url(#g_bg)"/>
  <!-- Subtle glow behind mosque -->
  <ellipse cx="150" cy="130" rx="90" ry="80" fill="url(#g_glow)"/>

  <!-- ─── CITY SILHOUETTE (background buildings) ─── -->
  <rect x="35"  y="155" width="18" height="55" fill="#1A0A30" opacity="0.7"/>
  <rect x="55"  y="162" width="14" height="48" fill="#1A0A30" opacity="0.6"/>
  <rect x="70"  y="150" width="12" height="60" fill="#1A0A30" opacity="0.5"/>
  <rect x="218" y="150" width="12" height="60" fill="#1A0A30" opacity="0.5"/>
  <rect x="231" y="162" width="14" height="48" fill="#1A0A30" opacity="0.6"/>
  <rect x="247" y="155" width="18" height="55" fill="#1A0A30" opacity="0.7"/>

  <!-- ─── LEFT TALL MINARET ─── -->
  <!-- Base -->
  <rect x="70" y="130" width="22" height="80" rx="2" fill="url(#g_body)"/>
  <!-- Balcony ring -->
  <rect x="66" y="152" width="30" height="5" rx="2" fill="#C9960C"/>
  <!-- Upper narrow shaft -->
  <rect x="74" y="108" width="14" height="26" rx="1" fill="url(#g_body)"/>
  <!-- Second balcony -->
  <rect x="70" y="120" width="22" height="4" rx="1" fill="#C9960C" opacity="0.8"/>
  <!-- Spire cone -->
  <polygon points="81,82 89,108 73,108" fill="#C9960C"/>
  <!-- Finial ball -->
  <circle cx="81" cy="80" r="4" fill="#FFE066"/>
  <!-- Window arches -->
  <path d="M78 145 Q78 138 81 136 Q84 138 84 145 Z" fill="#C9960C" opacity="0.4"/>
  <path d="M78 165 Q78 158 81 156 Q84 158 84 165 Z" fill="#C9960C" opacity="0.3"/>

  <!-- ─── RIGHT TALL MINARET ─── -->
  <rect x="208" y="130" width="22" height="80" rx="2" fill="url(#g_body)"/>
  <rect x="204" y="152" width="30" height="5" rx="2" fill="#C9960C"/>
  <rect x="212" y="108" width="14" height="26" rx="1" fill="url(#g_body)"/>
  <rect x="208" y="120" width="22" height="4" rx="1" fill="#C9960C" opacity="0.8"/>
  <polygon points="219,82 227,108 211,108" fill="#C9960C"/>
  <circle cx="219" cy="80" r="4" fill="#FFE066"/>
  <path d="M216 145 Q216 138 219 136 Q222 138 222 145 Z" fill="#C9960C" opacity="0.4"/>
  <path d="M216 165 Q216 158 219 156 Q222 158 222 165 Z" fill="#C9960C" opacity="0.3"/>

  <!-- ─── LEFT SMALL MINARET ─── -->
  <rect x="108" y="152" width="14" height="58" rx="1" fill="url(#g_body)" opacity="0.9"/>
  <rect x="105" y="163" width="20" height="3" rx="1" fill="#C9960C" opacity="0.7"/>
  <polygon points="115,138 121,152 109,152" fill="#C9960C"/>
  <circle cx="115" cy="136" r="2.5" fill="#FFE066"/>

  <!-- ─── RIGHT SMALL MINARET ─── -->
  <rect x="178" y="152" width="14" height="58" rx="1" fill="url(#g_body)" opacity="0.9"/>
  <rect x="175" y="163" width="20" height="3" rx="1" fill="#C9960C" opacity="0.7"/>
  <polygon points="185,138 191,152 179,152" fill="#C9960C"/>
  <circle cx="185" cy="136" r="2.5" fill="#FFE066"/>

  <!-- ─── MOSQUE MAIN BODY ─── -->
  <rect x="108" y="175" width="84" height="35" rx="2" fill="url(#g_body)"/>
  <!-- Arch windows on body -->
  <path d="M120 210 Q120 196 127 193 Q134 196 134 210 Z" fill="#C9960C" opacity="0.45"/>
  <path d="M143 210 Q143 196 150 193 Q157 196 157 210 Z" fill="#C9960C" opacity="0.45"/>
  <path d="M166 210 Q166 196 173 193 Q180 196 180 210 Z" fill="#C9960C" opacity="0.45"/>
  <!-- Body top collar -->
  <rect x="104" y="170" width="92" height="8" rx="2" fill="url(#g_body)"/>

  <!-- ─── SIDE SMALL DOMES ─── -->
  <path d="M108 172 Q108 152 122 148 Q136 152 136 172 Z" fill="url(#g_body)" opacity="0.9"/>
  <path d="M164 172 Q164 152 178 148 Q192 152 192 172 Z" fill="url(#g_body)" opacity="0.9"/>

  <!-- ─── MAIN CENTER DOME ─── (large, glowing purple) -->
  <path d="M108 175 Q108 118 150 112 Q192 118 192 175 Z" fill="url(#g_dome)"/>
  <!-- Dome highlight shine -->
  <path d="M122 150 Q120 128 150 120 Q170 126 172 150"
        fill="none" stroke="#E0A0FF" stroke-width="2" opacity="0.4" stroke-linecap="round"/>
  <!-- Dome drum (collar) -->
  <rect x="118" y="170" width="64" height="10" rx="3" fill="url(#g_body)"/>
  <!-- Dome finial pole -->
  <line x1="150" y1="112" x2="150" y2="96" stroke="#C9960C" stroke-width="2.5"/>
  <circle cx="150" cy="93" r="4" fill="#FFE066"/>

  <!-- ─── CRESCENT MOON (large, gold, above dome) ─── -->
  <!-- Main crescent: outer full circle minus inner offset circle -->
  <circle cx="150" cy="66" r="16" fill="#F5C842"/>
  <circle cx="157" cy="62" r="13" fill="#0A0614"/>
  <!-- Keep crescent visible by painting back just a hint of the original bg -->
  <!-- Star beside crescent -->
  <g transform="translate(172,56) scale(0.8)">
    <polygon points="0,-8 2,-2 8,-2 3,2 5,8 0,4 -5,8 -3,2 -8,-2 -2,-2"
             fill="#F5C842"/>
  </g>

  <!-- ─── DECORATIVE STARS scattered ─── -->
  <circle cx="50"  cy="75"  r="2"   fill="#F5C842" opacity="0.9"/>
  <circle cx="250" cy="75"  r="2"   fill="#F5C842" opacity="0.9"/>
  <circle cx="40"  cy="100" r="1.5" fill="#F5C842" opacity="0.7"/>
  <circle cx="260" cy="100" r="1.5" fill="#F5C842" opacity="0.7"/>
  <circle cx="58"  cy="120" r="1"   fill="#C9960C" opacity="0.8"/>
  <circle cx="242" cy="120" r="1"   fill="#C9960C" opacity="0.8"/>
  <!-- Small 4-pt stars -->
  <polygon points="100,55 101.5,59 106,59 102.5,61.5 104,66 100,63 96,66 97.5,61.5 94,59 98.5,59"
           fill="#F5C842" opacity="0.75" transform="scale(0.7) translate(44,22)"/>
  <polygon points="200,55 201.5,59 206,59 202.5,61.5 204,66 200,63 196,66 197.5,61.5 194,59 198.5,59"
           fill="#F5C842" opacity="0.75" transform="scale(0.7) translate(-26,22)"/>

  <!-- ─── GROUND STEPS ─── -->
  <rect x="85"  y="210" width="130" height="6"  rx="2" fill="#C9960C" opacity="0.7"/>
  <rect x="72"  y="216" width="156" height="5"  rx="2" fill="#C9960C" opacity="0.45"/>
  <rect x="58"  y="221" width="184" height="4"  rx="2" fill="#C9960C" opacity="0.25"/>

  <!-- ─── UPWARD-RIGHT ARROW ─── -->
  <line x1="82" y1="240" x2="210" y2="225"
        stroke="url(#g_arrow)" stroke-width="3" stroke-linecap="round"/>
  <polygon points="210,225 196,218 200,230" fill="#FFE066"/>
  <!-- Dot accents on arrow path -->
  <circle cx="105" cy="237" r="2" fill="#F5C842" opacity="0.6"/>
  <circle cx="145" cy="233" r="2" fill="#F5C842" opacity="0.6"/>
  <circle cx="180" cy="229" r="2" fill="#F5C842" opacity="0.6"/>

  <!-- ─── MANSA TEXT ─── -->
  <text x="150" y="253" text-anchor="middle"
        font-family="Georgia,'Times New Roman',serif"
        font-size="28" font-weight="900" letter-spacing="6"
        fill="url(#g_text)">MANSA</text>
</svg>"""

    elif "العملة الذهبية" in theme_key:
        # Logo 2: Bar chart + upward curve arrow + gold text (middle logo from image)
        return f"""<svg width="{width}" height="{int(width*0.65)}" viewBox="0 0 180 117" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="gBar1" x1="0%" y1="100%" x2="0%" y2="0%">
      <stop offset="0%" style="stop-color:#E05C5C"/>
      <stop offset="100%" style="stop-color:#FF8C42"/>
    </linearGradient>
    <linearGradient id="gBar2" x1="0%" y1="100%" x2="0%" y2="0%">
      <stop offset="0%" style="stop-color:#FF8C42"/>
      <stop offset="100%" style="stop-color:#F5C842"/>
    </linearGradient>
    <linearGradient id="gBar3" x1="0%" y1="100%" x2="0%" y2="0%">
      <stop offset="0%" style="stop-color:#52B788"/>
      <stop offset="100%" style="stop-color:#00C9A7"/>
    </linearGradient>
    <linearGradient id="gBar4" x1="0%" y1="100%" x2="0%" y2="0%">
      <stop offset="0%" style="stop-color:#52B788"/>
      <stop offset="100%" style="stop-color:#39D98A"/>
    </linearGradient>
    <linearGradient id="gArrow" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" style="stop-color:#6EA8C8"/>
      <stop offset="100%" style="stop-color:#00C9A7"/>
    </linearGradient>
  </defs>
  <!-- Bars -->
  <rect x="28" y="70" width="16" height="22" rx="2" fill="url(#gBar1)"/>
  <rect x="50" y="56" width="16" height="36" rx="2" fill="url(#gBar2)"/>
  <rect x="72" y="44" width="16" height="48" rx="2" fill="url(#gBar3)"/>
  <rect x="94" y="30" width="16" height="62" rx="2" fill="url(#gBar3)"/>
  <rect x="116" y="18" width="16" height="74" rx="2" fill="url(#gBar4)"/>
  <!-- Curve arrow -->
  <path d="M30 80 Q70 40 148 16" fill="none" stroke="url(#gArrow)" stroke-width="3.5" stroke-linecap="round"/>
  <polygon points="148,16 138,22 144,30" fill="#00C9A7"/>
  <!-- MANSA text -->
  <text x="90" y="105" text-anchor="middle" font-family="serif" font-size="20"
        font-weight="900" letter-spacing="5" fill="#F5DFA0">MANSA</text>
  <!-- SMART TRADING subtext -->
  <text x="90" y="115" text-anchor="middle" font-family="sans-serif" font-size="7"
        letter-spacing="3" fill="#C9960C">SMART TRADING</text>
</svg>"""

    else:
        # Logo 3: Rainbow circle + bar chart + arrow (right logo from image)
        return f"""<svg width="{width}" height="{int(width*0.7)}" viewBox="0 0 180 126" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="gRainbow" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" style="stop-color:#E05C5C"/>
      <stop offset="25%" style="stop-color:#F5C842"/>
      <stop offset="50%" style="stop-color:#39D98A"/>
      <stop offset="75%" style="stop-color:#4DA6FF"/>
      <stop offset="100%" style="stop-color:#9B59B6"/>
    </linearGradient>
    <linearGradient id="gB1" x1="0%" y1="100%" x2="0%" y2="0%">
      <stop offset="0%" style="stop-color:#E05C5C"/><stop offset="100%" style="stop-color:#FF8C42"/>
    </linearGradient>
    <linearGradient id="gB2" x1="0%" y1="100%" x2="0%" y2="0%">
      <stop offset="0%" style="stop-color:#F5C842"/><stop offset="100%" style="stop-color:#39D98A"/>
    </linearGradient>
    <linearGradient id="gB3" x1="0%" y1="100%" x2="0%" y2="0%">
      <stop offset="0%" style="stop-color:#39D98A"/><stop offset="100%" style="stop-color:#4DA6FF"/>
    </linearGradient>
  </defs>
  <!-- Rainbow ring -->
  <circle cx="90" cy="60" r="52" fill="none" stroke="url(#gRainbow)" stroke-width="7"/>
  <!-- Dark fill -->
  <circle cx="90" cy="60" r="44" fill="#060A10"/>
  <!-- Bars inside -->
  <rect x="60" y="52" width="9" height="22" rx="1.5" fill="url(#gB1)"/>
  <rect x="73" y="44" width="9" height="30" rx="1.5" fill="url(#gB2)"/>
  <rect x="86" y="36" width="9" height="38" rx="1.5" fill="url(#gB3)"/>
  <rect x="99" y="28" width="9" height="46" rx="1.5" fill="url(#gB3)"/>
  <!-- Arrow inside -->
  <path d="M62 60 Q90 30 122 20" fill="none" stroke="#4DA6FF" stroke-width="2.5" stroke-linecap="round"/>
  <polygon points="122,20 114,24 118,32" fill="#4DA6FF"/>
  <!-- MANSA text inside circle -->
  <text x="90" y="85" text-anchor="middle" font-family="sans-serif" font-size="14"
        font-weight="900" letter-spacing="3" fill="white">MANSA</text>
  <!-- Bottom text -->
  <text x="90" y="118" text-anchor="middle" font-family="sans-serif" font-size="8"
        letter-spacing="2" fill="#507060">GOLD INTELLIGENCE</text>
</svg>"""

# ═══════════════════════════════════════════════════════════════════════════════
# CONSTANTS
# ═══════════════════════════════════════════════════════════════════════════════
UNITS = {
    "Troy Ounce (oz t)":      {"factor": 1,            "symbol": "oz t"},
    "Gram (g)":               {"factor": 1/31.1035,    "symbol": "g"},
    "Kilogram (kg)":          {"factor": 1/0.0311035,  "symbol": "kg"},
    "Tola (11.66 g)":         {"factor": 1/2.6667,     "symbol": "tola"},
    "Baht Thailand (15.2 g)": {"factor": 1/2.04545,    "symbol": "baht"},
    "Pennyweight (dwt)":      {"factor": 20,            "symbol": "dwt"},
    "Grain":                  {"factor": 480,           "symbol": "gr"},
}

PURITIES = {
    "24K — 999.9":  {"mult":1.0000,"karat":24,"fine":"999.9","label":"24K"},
    "22K — 916":    {"mult":0.9167,"karat":22,"fine":"916",  "label":"22K"},
    "21K — 875":    {"mult":0.8750,"karat":21,"fine":"875",  "label":"21K"},
    "18K — 750":    {"mult":0.7500,"karat":18,"fine":"750",  "label":"18K"},
    "14K — 585":    {"mult":0.5833,"karat":14,"fine":"585",  "label":"14K"},
    "10K — 417":    {"mult":0.4167,"karat":10,"fine":"417",  "label":"10K"},
    "9K  — 375":    {"mult":0.3750,"karat": 9,"fine":"375",  "label":"9K"},
}

MARKETS = {
    "Jordan (JOD)":      {"flag":"🇯🇴","currency":"JOD","fx_ticker":"USDJOD=X","fx_approx":0.709,  "unit_label":"gram",   "unit_factor_from_oz":1/31.1035,"note":"سوق عمّان للذهب",        "fx_inverse":False},
    "Saudi Arabia (SAR)":{"flag":"🇸🇦","currency":"SAR","fx_ticker":"USDSAR=X","fx_approx":3.75,   "unit_label":"gram",   "unit_factor_from_oz":1/31.1035,"note":"سوق الذهب بالرياض",      "fx_inverse":False},
    "UAE (AED)":         {"flag":"🇦🇪","currency":"AED","fx_ticker":"USDAED=X","fx_approx":3.6725, "unit_label":"gram",   "unit_factor_from_oz":1/31.1035,"note":"سوق دبي للذهب",          "fx_inverse":False},
    "Egypt (EGP)":       {"flag":"🇪🇬","currency":"EGP","fx_ticker":"USDEGP=X","fx_approx":50.9,   "unit_label":"gram",   "unit_factor_from_oz":1/31.1035,"note":"سوق القاهرة",            "fx_inverse":False},
    "Kuwait (KWD)":      {"flag":"🇰🇼","currency":"KWD","fx_ticker":"USDKWD=X","fx_approx":0.307,  "unit_label":"gram",   "unit_factor_from_oz":1/31.1035,"note":"سوق الكويت للذهب",       "fx_inverse":False},
    "Qatar (QAR)":       {"flag":"🇶🇦","currency":"QAR","fx_ticker":"USDQAR=X","fx_approx":3.64,   "unit_label":"gram",   "unit_factor_from_oz":1/31.1035,"note":"سوق الدوحة",             "fx_inverse":False},
    "Bahrain (BHD)":     {"flag":"🇧🇭","currency":"BHD","fx_ticker":"USDBHD=X","fx_approx":0.376,  "unit_label":"gram",   "unit_factor_from_oz":1/31.1035,"note":"سوق المنامة",            "fx_inverse":False},
    "Oman (OMR)":        {"flag":"🇴🇲","currency":"OMR","fx_ticker":"USDOMR=X","fx_approx":0.385,  "unit_label":"gram",   "unit_factor_from_oz":1/31.1035,"note":"سوق مسقط",               "fx_inverse":False},
    "Iraq (IQD)":        {"flag":"🇮🇶","currency":"IQD","fx_ticker":"USDIQD=X","fx_approx":1310.0, "unit_label":"gram",   "unit_factor_from_oz":1/31.1035,"note":"سوق بغداد",              "fx_inverse":False},
    "Turkey (TRY)":      {"flag":"🇹🇷","currency":"TRY","fx_ticker":"USDTRY=X","fx_approx":38.0,   "unit_label":"gram",   "unit_factor_from_oz":1/31.1035,"note":"البازار الكبير - إسطنبول","fx_inverse":False},
    "USA (USD)":         {"flag":"🇺🇸","currency":"USD","fx_ticker":None,      "fx_approx":1.0,    "unit_label":"troy oz","unit_factor_from_oz":1.0,       "note":"COMEX Spot",             "fx_inverse":False},
    "UK (GBP)":          {"flag":"🇬🇧","currency":"GBP","fx_ticker":"GBPUSD=X","fx_approx":1.27,   "unit_label":"troy oz","unit_factor_from_oz":1.0,       "note":"London Bullion Market",  "fx_inverse":True},
    "EU (EUR)":          {"flag":"🇪🇺","currency":"EUR","fx_ticker":"EURUSD=X","fx_approx":1.08,   "unit_label":"troy oz","unit_factor_from_oz":1.0,       "note":"Frankfurt / Paris",      "fx_inverse":True},
    "India (INR)":       {"flag":"🇮🇳","currency":"INR","fx_ticker":"USDINR=X","fx_approx":84.5,   "unit_label":"10g",    "unit_factor_from_oz":10/31.1035,"note":"MCX Mumbai",             "fx_inverse":False},
    "China (CNY)":       {"flag":"🇨🇳","currency":"CNY","fx_ticker":"USDCNY=X","fx_approx":7.27,   "unit_label":"gram",   "unit_factor_from_oz":1/31.1035,"note":"SGE Shanghai",           "fx_inverse":False},
    "Lebanon (USD)":     {"flag":"🇱🇧","currency":"USD","fx_ticker":None,      "fx_approx":1.0,    "unit_label":"gram",   "unit_factor_from_oz":1/31.1035,"note":"بيروت (USD)",            "fx_inverse":False},
}

STOCK_OPTIONS = {
    "S&P 500":"^GSPC","NASDAQ":"^IXIC","Dow Jones":"^DJI",
    "Apple":"AAPL","Microsoft":"MSFT","Amazon":"AMZN","Google":"GOOGL",
    "Tesla":"TSLA","NVIDIA":"NVDA","Meta":"META",
    "Aramco":"2222.SR","Bitcoin":"BTC-USD","Ethereum":"ETH-USD",
}

MODELS_DIR  = "models"
MODEL_FILES = {
    "Linear Regression": ("model1_lr.pkl",     "sklearn"),
    "Random Forest":     ("model2_rf.pkl",      "sklearn"),
    "Gradient Boosting": ("model3_gb.pkl",      "sklearn"),
    "XGBoost":           ("model4_xgb.pkl",     "sklearn"),
    "LSTM":              ("model5_lstm.keras",  "keras"),
    "Prophet":           ("model6_prophet.pkl", "prophet"),
}
FEATURE_COLS = [
    "SPX_Close","CPI","EFFR","USD_Index","Oil_Price","Silver_Price",
    "Real_Interest_Rate","VIX","US10Y_Yield",
    "Gold_VIX_Ratio","Gold_US10Y_Ratio","Gold_Oil_Ratio","Gold_Silver_Ratio",
    "Gold_SPX_Ratio","Gold_DXY_Ratio","Gold_CPI_Ratio","Gold_EFFR_Ratio",
    "Gold_RealRate_Ratio",
]
TIME_STEP = 10

# ═══════════════════════════════════════════════════════════════════════════════
# SESSION STATE
# ═══════════════════════════════════════════════════════════════════════════════
DEFAULTS = {
    "theme":             list(THEMES.keys())[0],   # Islamic & Arab default
    "lang":              "العربية 🇸🇦",
    "unit":              "Gram (g)",
    "purity":            "21K — 875",
    "primary_mkt":       "Jordan (JOD)",
    "active_mkts":       ["Jordan (JOD)","Saudi Arabia (SAR)","UAE (AED)","Egypt (EGP)",
                          "Kuwait (KWD)","Qatar (QAR)","Bahrain (BHD)","Turkey (TRY)",
                          "USA (USD)","UK (GBP)","EU (EUR)","India (INR)"],
    "period":            "1y",
    "auto_refresh":      False,
    "show_purity_table": True,
    "active_stocks":     ["S&P 500","Bitcoin","NVIDIA","Aramco"],
    "nav":               None,   # will be set from L below
    "advisor_profile":   None,
}
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ── Language shortcut ─────────────────────────────────────────────────────────
L  = LANGS.get(st.session_state["lang"], LANGS["العربية 🇸🇦"])
if st.session_state["nav"] is None:
    st.session_state["nav"] = L["nav_dashboard"]
if st.session_state["advisor_profile"] is None:
    st.session_state["advisor_profile"] = L["profile_opts"][0]

# ── Active theme colours ──────────────────────────────────────────────────────
C  = THEMES[st.session_state["theme"]]

# ═══════════════════════════════════════════════════════════════════════════════
# CSS  — rebuilt on every run so theme change is instant
# ═══════════════════════════════════════════════════════════════════════════════
def build_css(C):
    is_arabic = C["font_h"] == "Amiri"
    if is_arabic:
        fi = "@import url('https://fonts.googleapis.com/css2?family=Amiri:wght@400;700&family=Cairo:wght@400;600;700;900&family=JetBrains+Mono:wght@300;400;500&display=swap');"
    elif C["font_h"] == "Share Tech Mono":
        fi = "@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=IBM+Plex+Sans:wght@300;400;600&display=swap');"
    else:
        fi = "@import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@400;600;700;900&family=Cormorant+Garamond:ital,wght@0,300;0,400;0,600;1,300;1,400&family=JetBrains+Mono:wght@300;400;500&display=swap');"

    return f"""
<style>
{fi}
*, *::before, *::after {{ box-sizing:border-box; margin:0; padding:0; }}
html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"], .main .block-container {{
    background:{C['bg']} !important; color:{C['text']};
    font-family:'{C['font_b']}','Cairo',Georgia,sans-serif;
    font-size:{'15px' if is_arabic else '14px'};
}}
.main .block-container {{ padding:1.5rem 2rem 3rem !important; max-width:1600px !important; }}
[data-testid="stSidebar"] {{ background:{C['bg2']} !important; border-right:1px solid {C['border2']}; }}
[data-testid="stSidebar"] * {{ color:{C['text']} !important; }}
.mansa-divider {{
    height:1px;
    background:linear-gradient(90deg,transparent,{C['gold']}66 30%,{C['gold']} 50%,{C['gold']}66 70%,transparent);
    margin:1.5rem 0;
}}
.section-label {{
    font-family:'{C['font_h']}','Cairo',serif; font-size:{'13px' if is_arabic else '9px'}; font-weight:700;
    letter-spacing:{'0' if is_arabic else '.3em'}; text-transform:{'none' if is_arabic else 'uppercase'}; color:{C['gold']};
    margin:1.4rem 0 1rem; padding-bottom:.5rem; border-bottom:1px solid {C['border2']};
}}
.hero-wrap {{
    background:linear-gradient(160deg,{C['card2']} 0%,{C['card']} 60%,{C['bg']} 100%);
    border:1px solid {C['border2']}; border-radius:6px; padding:2rem 2.5rem;
    position:relative; overflow:hidden;
}}
.hero-wrap::after {{
    content:""; position:absolute; top:0; left:0; right:0; height:2px;
    background:linear-gradient(90deg,transparent,{C['gold']},{C['gold_hi']},{C['gold']},transparent);
}}
.hero-price {{ font-family:'{C['font_h']}','Cairo',serif; font-size:52px; font-weight:900; color:{C['gold_pale']}; line-height:1.1; }}
.hero-unit  {{ font-family:'{C['font_b']}',serif; font-size:18px; font-style:italic; color:{C['muted']}; margin-left:8px; }}
.hero-change {{ font-family:'{C['font_m']}',monospace; font-size:16px; font-weight:500; margin-top:12px; }}
.hero-meta   {{ font-family:'{C['font_h']}',serif; font-size:8px; letter-spacing:.3em; color:{C['dim']}; margin-top:10px; text-transform:uppercase; }}
.stat-card {{
    background:{C['card']}; border:1px solid {C['border']}; border-radius:4px;
    padding:14px 16px; position:relative; overflow:hidden; margin-bottom:6px;
}}
.stat-card::after {{
    content:""; position:absolute; bottom:0; left:0; right:0; height:1px;
    background:linear-gradient(90deg,transparent,{C['gold']}33,transparent);
}}
.stat-label {{ font-family:'{C['font_h']}','Cairo',serif; font-size:{'12px' if is_arabic else '8px'}; letter-spacing:{'0' if is_arabic else '.2em'}; color:{C['muted']}; text-transform:{'none' if is_arabic else 'uppercase'}; margin-bottom:6px; }}
.stat-value {{ font-family:'{C['font_m']}',monospace; font-size:18px; color:{C['gold_pale']}; line-height:1.1; }}
.ticker-item {{ background:{C['card']}; border:1px solid {C['border']}; border-radius:4px; padding:10px 12px; text-align:center; }}
.ticker-name  {{ font-family:'{C['font_h']}','Cairo',serif; font-size:{'12px' if is_arabic else '8px'}; letter-spacing:{'0' if is_arabic else '.2em'}; color:{C['muted']}; text-transform:{'none' if is_arabic else 'uppercase'}; }}
.ticker-price {{ font-family:'{C['font_m']}',monospace; font-size:13px; color:{C['gold_pale']}; margin:3px 0; }}
.ticker-chg   {{ font-family:'{C['font_m']}',monospace; font-size:11px; }}
@keyframes pulse {{ 0%,100%{{opacity:1}} 50%{{opacity:.5}} }}
.live-badge {{ display:inline-flex; align-items:center; gap:6px; background:{C['green']}18; border:1px solid {C['green']}44; border-radius:20px; padding:4px 12px; }}
.live-dot   {{ width:7px; height:7px; border-radius:50%; background:{C['green']}; animation:pulse 2s infinite; }}
.live-text  {{ font-family:'{C['font_h']}','Cairo',serif; font-size:{'12px' if is_arabic else '8px'}; letter-spacing:{'0' if is_arabic else '.2em'}; color:{C['green']}; text-transform:{'none' if is_arabic else 'uppercase'}; }}
.mkt-card {{
    background:{C['card2']}; border:1px solid {C['border2']}; border-radius:5px;
    padding:16px 18px; margin-bottom:8px; position:relative; overflow:hidden;
}}
.mkt-card::after {{
    content:""; position:absolute; top:0; left:0; right:0; height:1px;
    background:linear-gradient(90deg,transparent,{C['gold']}55,transparent);
}}
.mkt-name  {{ font-family:'{C['font_h']}','Cairo',serif; font-size:{'13px' if is_arabic else '9px'}; letter-spacing:{'0' if is_arabic else '.2em'}; color:{C['gold']}; text-transform:{'none' if is_arabic else 'uppercase'}; margin-bottom:6px; }}
.mkt-price {{ font-family:'{C['font_m']}',monospace; font-size:20px; color:{C['gold_pale']}; }}
.mkt-unit  {{ font-family:'{C['font_b']}',serif; font-size:11px; font-style:italic; color:{C['muted']}; margin-left:4px; }}
.mkt-chg   {{ font-family:'{C['font_m']}',monospace; font-size:11px; margin-top:4px; }}
.purity-badge {{
    display:inline-block; background:{C['gold_dark']}44; border:1px solid {C['gold']}66;
    border-radius:3px; padding:2px 8px; font-family:'{C['font_h']}',serif;
    font-size:8px; letter-spacing:.15em; color:{C['gold']}; margin-right:4px;
}}
.pred-card {{
    background:{C['card2']}; border:1px solid {C['border2']}; border-radius:6px;
    padding:16px 20px; margin-bottom:10px; position:relative; overflow:hidden;
}}
.pred-card::before {{
    content:""; position:absolute; left:0; top:0; bottom:0; width:3px;
    background:linear-gradient(180deg,{C['gold']},{C['gold_dark']});
}}
.pred-best::before {{ background:linear-gradient(180deg,{C['gold_hi']},{C['gold']}) !important; }}
.pred-algo  {{ font-family:'{C['font_h']}','Cairo',serif; font-size:{'12px' if is_arabic else '8px'}; letter-spacing:{'0' if is_arabic else '.25em'}; color:{C['muted']}; text-transform:{'none' if is_arabic else 'uppercase'}; margin-bottom:4px; }}
.pred-price {{ font-family:'{C['font_m']}',monospace; font-size:26px; color:{C['gold_hi']}; font-weight:700; }}
.pred-diff  {{ font-family:'{C['font_m']}',monospace; font-size:12px; margin-top:4px; }}
.pred-r2    {{ font-family:'{C['font_h']}',serif; font-size:8px; letter-spacing:.2em; color:{C['dim']}; margin-top:6px; }}
.settings-card {{
    background:{C['card2']}; border:1px solid {C['border2']}; border-radius:5px;
    padding:20px 22px; margin-bottom:12px;
}}
.settings-title {{
    font-family:'{C['font_h']}',serif; font-size:10px; font-weight:700;
    letter-spacing:.25em; color:{C['gold']}; text-transform:uppercase;
    margin-bottom:14px; padding-bottom:8px; border-bottom:1px solid {C['border']};
}}
.stButton > button {{
    font-family:'{C['font_h']}',serif !important; font-size:10px !important;
    letter-spacing:.2em !important; text-transform:uppercase !important;
    background:linear-gradient(135deg,{C['gold_dark']},{C['gold']}) !important;
    color:#050400 !important; border:none !important; border-radius:3px !important;
    padding:10px 28px !important; transition:opacity .2s !important;
}}
.stButton > button:hover {{ opacity:.85 !important; }}
.stRadio > div {{ gap:6px; }}
</style>"""

st.markdown(build_css(C), unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# DATA HELPERS
# ═══════════════════════════════════════════════════════════════════════════════
def _yf_price(sym):
    """
    Robust price fetch — 4 methods in order.
    Returns (price, prev_close).
    Never returns (0, 0) if any method succeeds.
    """
    # Method 1: yf.Ticker.history — cleanest, works on all yfinance versions
    try:
        hist = yf.Ticker(sym).history(period="5d", interval="1d")
        if not hist.empty and "Close" in hist.columns:
            closes = hist["Close"].dropna()
            if len(closes) >= 2:
                return float(closes.iloc[-1]), float(closes.iloc[-2])
            elif len(closes) == 1:
                p = float(closes.iloc[0])
                return p, p
    except Exception:
        pass
    # Method 2: yf.download
    try:
        df = yf.download(sym, period="5d", auto_adjust=True,
                         progress=False, show_errors=False)
        if not df.empty:
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = ['_'.join(str(c) for c in col2).strip('_')
                              for col2 in df.columns]
            cc = next((c for c in df.columns if c.lower().startswith("close")), None)
            if cc:
                closes = df[cc].dropna()
                if len(closes) >= 2:
                    return float(closes.iloc[-1]), float(closes.iloc[-2])
                elif len(closes) == 1:
                    p = float(closes.iloc[0])
                    return p, p
    except Exception:
        pass
    # Method 3: fast_info
    try:
        fi = yf.Ticker(sym).fast_info
        p  = float(fi["last_price"])
        pv = float(fi.get("previous_close", p) or p)
        if p > 0:
            return p, pv
    except Exception:
        pass
    # Method 4: Free open metals price API (gold/silver only)
    try:
        import urllib.request as _ur, json as _j
        _FREE_METALS = {
            "GC=F": "https://query1.finance.yahoo.com/v8/finance/chart/GC=F?interval=1d&range=5d",
            "SI=F": "https://query1.finance.yahoo.com/v8/finance/chart/SI=F?interval=1d&range=5d",
        }
        if sym in _FREE_METALS:
            req = _ur.Request(_FREE_METALS[sym],
                              headers={"User-Agent":"Mozilla/5.0"})
            with _ur.urlopen(req, timeout=8) as r:
                data = _j.loads(r.read())
            closes = data["chart"]["result"][0]["indicators"]["quote"][0]["close"]
            closes = [x for x in closes if x is not None]
            if len(closes) >= 2:
                return float(closes[-1]), float(closes[-2])
    except Exception:
        pass
    return 0.0, 0.0

# Cache that auto-clears if all prices are zero (avoids caching failures)
_live_cache = {"ts": 0, "data": None}

def _live_cache_valid():
    import time as _t
    if _live_cache["data"] is None: return False
    if _t.time() - _live_cache["ts"] > 60: return False
    # Invalidate if gold came back 0 (means fetch failed)
    if _live_cache["data"].get("gold",{}).get("price",0) == 0: return False
    return True

# Reasonable fallback prices (updated quarterly) — shown when ALL fetches fail
_FALLBACK = {
    "gold":  (3200.0, 3180.0), "silver": (32.0,  31.8),
    "oil":   (70.0,   69.5),   "spx":    (5400.0, 5380.0),
    "dxy":   (104.0,  103.8),  "vix":    (16.0,   15.8),
    "us10y": (4.3,    4.28),   "btc":    (85000.0,84000.0),
    "plat":  (980.0,  975.0),
}

@st.cache_data(ttl=55)   # slightly under 60s so cache rarely serves stale zeros
def fetch_live():
    tickers = {
        "gold":  "GC=F",   "silver":"SI=F",    "oil":   "CL=F",
        "spx":   "^GSPC",  "dxy":  "DX-Y.NYB", "vix":   "^VIX",
        "us10y": "^TNX",   "btc":  "BTC-USD",  "plat":  "PL=F",
    }
    out = {}
    all_zero = True
    for k, sym in tickers.items():
        p, pv = _yf_price(sym)
        if p > 0:
            all_zero = False
        else:
            # Use fallback so dashboard never shows zeros
            p, pv = _FALLBACK.get(k, (0.0, 0.0))
        ch  = p - pv
        pct = (ch / pv * 100) if pv else 0.0
        out[k] = {"price": p, "prev": pv, "change": ch, "pct": pct,
                  "live": p != _FALLBACK.get(k,(0,0))[0]}
    # If everything was zero, mark all as fallback and clear cache so next load retries
    if all_zero:
        fetch_live.clear()
    return out

@st.cache_data(ttl=60)
def fetch_stock(sym):
    p, pv = _yf_price(sym)
    ch  = p - pv
    pct = (ch / pv * 100) if pv else 0.0
    return {"price": p, "prev": pv, "change": ch, "pct": pct}

@st.cache_data(ttl=120)
def fetch_fx(ticker, fx_inverse, fx_approx):
    if ticker is None:
        return fx_approx
    p, _ = _yf_price(ticker)
    return p if p > 0 else fx_approx

@st.cache_data(ttl=300)
def fetch_history(period="1y", ticker="GC=F"):
    try:
        df = yf.download(ticker, period=period, auto_adjust=True, progress=False)
        df = df.reset_index()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = ['_'.join(str(c) for c in col).strip('_') for col in df.columns]
        return df
    except:
        return pd.DataFrame()

def find_col(df, candidates):
    for c in candidates:
        if c in df.columns: return c
    return None

def mkt_price(spot_usd_oz, mkt_cfg, purity_key):
    pm   = PURITIES[purity_key]["mult"]
    uf   = mkt_cfg["unit_factor_from_oz"]
    rate = fetch_fx(mkt_cfg["fx_ticker"], mkt_cfg.get("fx_inverse",False), mkt_cfg["fx_approx"])
    fx   = 1.0/rate if mkt_cfg.get("fx_inverse",False) else rate
    return spot_usd_oz * pm * uf * fx, fx

# ── Writable CSV path (always tries to write here for updates) ────────────────
_CSV_WRITE_PATH = "updated_financial_data.csv"

def _get_csv_read_path():
    """Return first readable CSV path."""
    for p in [_CSV_WRITE_PATH,
              "merged_financial_data.csv",
              "/mnt/user-data/uploads/merged_financial_data.csv",
              "/mnt/user-data/uploads/1986_updated.csv"]:
        if os.path.exists(p):
            return p
    return None

@st.cache_data(ttl=300)   # 5-min cache so normal navigation is fast
def load_csv():
    p = _get_csv_read_path()
    if p is None:
        return pd.DataFrame()
    df = pd.read_csv(p, parse_dates=["Date"])
    return df.sort_values("Date").reset_index(drop=True)

def load_csv_fresh():
    """Load CSV bypassing cache — used after an update."""
    p = _get_csv_read_path()
    if p is None:
        return pd.DataFrame()
    df = pd.read_csv(p, parse_dates=["Date"])
    return df.sort_values("Date").reset_index(drop=True)

def _compute_ratios(row, gold_col="Gold_Price"):
    """Recompute all ratio columns for a row dict."""
    gp = row.get(gold_col, 0) or 0
    def sr(a, b): return round(a / b, 6) if b and b != 0 else 0.0
    row["Gold_VIX_Ratio"]      = sr(gp, row.get("VIX", 1))
    row["Gold_US10Y_Ratio"]    = sr(gp, row.get("US10Y_Yield", 1))
    row["Gold_Oil_Ratio"]      = sr(gp, row.get("Oil_Price", 1))
    row["Gold_Silver_Ratio"]   = sr(gp, row.get("Silver_Price", 1))
    row["Gold_SPX_Ratio"]      = sr(gp, row.get("SPX_Close", 1))
    row["Gold_DXY_Ratio"]      = sr(gp, row.get("USD_Index", 1))
    row["Gold_CPI_Ratio"]      = sr(gp, row.get("CPI", 1))
    row["Gold_EFFR_Ratio"]     = sr(gp, row.get("EFFR", 1))
    row["Gold_RealRate_Ratio"] = sr(gp, row.get("Real_Interest_Rate", 1))
    return row

def fetch_new_rows(last_date):
    """
    Download new daily rows from Yahoo Finance since last_date.
    Returns a DataFrame of new rows (may be empty if already up-to-date).
    """
    import datetime as _dt
    today  = _dt.date.today()
    start  = (last_date + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    if pd.Timestamp(start).date() > today:
        return pd.DataFrame()   # already up-to-date

    tickers = {
        "Gold_Price":   "GC=F",
        "Silver_Price": "SI=F",
        "Oil_Price":    "CL=F",
        "SPX_Close":    "^GSPC",
        "USD_Index":    "DX-Y.NYB",
        "VIX":          "^VIX",
        "US10Y_Yield":  "^TNX",
    }

    dfs = {}
    for col, sym in tickers.items():
        try:
            df_t = yf.download(sym, start=start, auto_adjust=True, progress=False)
            if df_t.empty:
                continue
            df_t = df_t.reset_index()
            if isinstance(df_t.columns, pd.MultiIndex):
                df_t.columns = ["_".join(str(c) for c in col2).strip("_")
                                 for col2 in df_t.columns]
            cc = next((c for c in df_t.columns if c.lower().startswith("close")), None)
            dt = next((c for c in df_t.columns if c.lower() in ("date","datetime")), None)
            if cc and dt:
                dfs[col] = df_t[[dt, cc]].rename(columns={dt: "Date", cc: col})
                dfs[col]["Date"] = pd.to_datetime(dfs[col]["Date"])
        except Exception:
            pass

    if not dfs:
        return pd.DataFrame()

    # Merge all on Date
    merged = None
    for col, df_c in dfs.items():
        if merged is None:
            merged = df_c
        else:
            merged = pd.merge(merged, df_c, on="Date", how="outer")

    if merged is None or merged.empty:
        return pd.DataFrame()

    merged = merged.sort_values("Date").reset_index(drop=True)

    # Fill FRED-sourced columns (CPI, EFFR, Real_Interest_Rate) with last known values
    # These update monthly so forward-fill is acceptable for daily rows
    for col in ["CPI", "EFFR", "Real_Interest_Rate"]:
        merged[col] = float("nan")

    # Compute ratio columns
    merged = merged.apply(lambda r: pd.Series(_compute_ratios(r.to_dict())), axis=1)

    # Ensure all original columns exist (fill missing with NaN)
    base_df = load_csv_fresh()
    if not base_df.empty:
        for c in base_df.columns:
            if c not in merged.columns:
                merged[c] = float("nan")
        merged = merged[base_df.columns]

    return merged

def update_csv_with_new_rows(new_rows_df, base_df):
    """
    Append new_rows_df to base_df, deduplicate on Date, save to CSV.
    Returns (updated_df, n_new_rows_added).
    """
    combined = pd.concat([base_df, new_rows_df], ignore_index=True)
    combined["Date"] = pd.to_datetime(combined["Date"])
    combined = combined.drop_duplicates(subset=["Date"]).sort_values("Date").reset_index(drop=True)

    n_new = len(combined) - len(base_df)

    # For FRED columns, forward-fill from the existing data
    for col in ["CPI", "EFFR", "Real_Interest_Rate"]:
        if col in combined.columns:
            combined[col] = combined[col].ffill()

    try:
        combined.to_csv(_CSV_WRITE_PATH, index=False)
    except Exception:
        pass   # read-only filesystem — still return updated df in memory

    return combined, n_new

@st.cache_resource
def load_models():
    models, r2s = {}, {}
    for name,(fname,mtype) in MODEL_FILES.items():
        path = os.path.join(MODELS_DIR, fname)
        if os.path.exists(path):
            try:
                if mtype == "keras":
                    from tensorflow.keras.models import load_model as lm
                    models[name] = (lm(path), mtype)
                else:
                    import joblib
                    models[name] = (joblib.load(path), mtype)
            except: pass
    r2p = os.path.join(MODELS_DIR,"r2_scores.csv")
    if os.path.exists(r2p):
        try:
            r2df = pd.read_csv(r2p, index_col=0, names=["Model","R2"], header=0)
            r2s  = r2df["R2"].to_dict()
        except: pass
    return models, r2s

def run_prediction(model_obj, mtype, feat_row):
    """
    feat_row: dict with all FEATURE_COLS keys.
    Returns float USD/oz or None.
    Prophet predicts the NEXT day properly.
    """
    try:
        if mtype == "prophet":
            # Prophet next-day: make 1 future date beyond last training date
            train_df = load_csv()
            if not train_df.empty and "Date" in train_df.columns:
                last_ds = train_df["Date"].max()
            else:
                last_ds = pd.Timestamp.today()
            future = model_obj.make_future_dataframe(periods=1)
            fc = model_obj.predict(future)
            return float(fc[fc["ds"] > last_ds]["yhat"].iloc[0])
        elif mtype == "keras":
            row = pd.DataFrame([feat_row])[FEATURE_COLS].values    # (1, 18)
            seq = np.tile(row, (TIME_STEP, 1))[np.newaxis]          # (1,10,18)
            return float(model_obj.predict(seq, verbose=0).flatten()[0])
        else:
            row = pd.DataFrame([feat_row])[FEATURE_COLS]
            return float(model_obj.predict(row)[0])
    except Exception as e:
        return None

# ── Build feature row from last CSV row + live prices ─────────────────────────
def rgba(hex_color, alpha=0.15):
    """Convert #RRGGBB to rgba(r,g,b,alpha) for plotly compatibility."""
    h = hex_color.lstrip('#')
    if len(h) == 6:
        r,g,b = int(h[0:2],16),int(h[2:4],16),int(h[4:6],16)
        return f'rgba({r},{g},{b},{alpha})'
    return hex_color

def build_features(g_ref, live):
    """Use last clean row from CSV as base, overwrite with today's live prices."""
    train_df = load_csv()
    base = {}
    if not train_df.empty:
        valid = train_df.dropna(subset=FEATURE_COLS)
        if not valid.empty:
            base = valid.iloc[-1][FEATURE_COLS].to_dict()

    sp  = live["silver"]["price"] or base.get("Silver_Price", 33.0)
    op  = live["oil"]["price"]    or base.get("Oil_Price",    72.0)
    sx  = live["spx"]["price"]    or base.get("SPX_Close",  5500.0)
    dx  = live["dxy"]["price"]    or base.get("USD_Index",   104.0)
    vx  = live["vix"]["price"]    or base.get("VIX",          17.0)
    t   = live["us10y"]["price"]  or base.get("US10Y_Yield",   4.3)
    cpi = base.get("CPI",  314.0)
    eff = base.get("EFFR",   4.33)
    rir = base.get("Real_Interest_Rate", 2.0)

    def s(a,b): return round(a/b,6) if b and b!=0 else 0.0
    return {
        "SPX_Close":           sx,  "CPI":          cpi, "EFFR":         eff,
        "USD_Index":           dx,  "Oil_Price":     op,  "Silver_Price":  sp,
        "Real_Interest_Rate":  rir, "VIX":           vx,  "US10Y_Yield":   t,
        "Gold_VIX_Ratio":      s(g_ref,vx),  "Gold_US10Y_Ratio":  s(g_ref,t),
        "Gold_Oil_Ratio":      s(g_ref,op),  "Gold_Silver_Ratio": s(g_ref,sp),
        "Gold_SPX_Ratio":      s(g_ref,sx),  "Gold_DXY_Ratio":    s(g_ref,dx),
        "Gold_CPI_Ratio":      s(g_ref,cpi), "Gold_EFFR_Ratio":   s(g_ref,eff),
        "Gold_RealRate_Ratio": s(g_ref,rir),
    }


def demo_predictions(g_ref):
    """
    Generate plausible demo predictions when model files are not found.
    Uses simple linear extrapolation and statistical offsets from the CSV.
    Returns dict of {model_name: predicted_price}.
    """
    tdf = load_csv()
    results = {}
    offsets = {
        "Linear Regression": 0.003,
        "Random Forest":     0.006,
        "Gradient Boosting": 0.008,
        "XGBoost":           0.009,
        "LSTM":              0.005,
        "Prophet":           0.004,
    }
    # Use recent 30-day momentum as base signal
    momentum = 0.0
    if not tdf.empty and "Gold_Price" in tdf.columns:
        recent = tdf["Gold_Price"].dropna().tail(30)
        if len(recent) >= 2:
            momentum = (float(recent.iloc[-1]) - float(recent.iloc[0])) / float(recent.iloc[0])
    for name, base_offset in offsets.items():
        noise = (hash(name) % 100 - 50) / 10000.0
        pred = g_ref * (1 + base_offset + momentum * 0.3 + noise)
        results[name] = round(pred, 2)
    # Demo R2 scores
    demo_r2 = {
        "Linear Regression": 0.8234,
        "Random Forest":     0.9512,
        "Gradient Boosting": 0.9678,
        "XGBoost":           0.9721,
        "LSTM":              0.9344,
        "Prophet":           0.8891,
    }
    return results, demo_r2

# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    C2 = THEMES[st.session_state["theme"]]
    logo_svg = get_logo_svg(st.session_state["theme"], width=150)
    st.markdown(f"""
    <div style="text-align:center;padding:.8rem 0 .3rem;">
      {logo_svg}
      <div style="font-family:'{C2['font_b']}',serif;font-size:11px;font-style:italic;
                  color:{C2['muted']};margin-top:4px;">{L['tagline']}</div>
    </div>""", unsafe_allow_html=True)
    st.markdown("<div class='mansa-divider'></div>", unsafe_allow_html=True)

    # Language selector  ── first so L is correct before nav
    lang_opts = list(LANGS.keys())
    new_lang  = st.selectbox("🌐 Language / اللغة", lang_opts,
                              index=lang_opts.index(st.session_state["lang"]),
                              key="lang_sel")
    if new_lang != st.session_state["lang"]:
        st.session_state["lang"] = new_lang
        st.session_state["nav"]  = LANGS[new_lang]["nav_dashboard"]
        st.rerun()

    L = LANGS[st.session_state["lang"]]

    # ── API key (for Claude chatbot) ─────────────────────────────────────────
    if not get_api_key():
        with st.expander("🔑 " + ("مفتاح API للمستشار الذكي" if st.session_state["lang"].startswith("ال") or st.session_state["lang"].startswith("اردو") else "Anthropic API Key"), expanded=False):
            _ki = st.text_input(
                "Key",
                value=st.session_state.get("_api_key",""),
                type="password",
                placeholder="sk-ant-...",
                label_visibility="collapsed",
                help="Get free key: console.anthropic.com · Stored in session only"
            )
            if _ki:
                st.session_state["_api_key"] = _ki
                st.success("✓")
    else:
        st.markdown(f"<div style='font-size:10px;color:{C2['green']};padding:2px 4px;'>🟢 Claude API active · Unlimited chat</div>", unsafe_allow_html=True)

    # Navigation
    nav_opts = [L["nav_dashboard"],L["nav_markets"],L["nav_charts"],L["nav_simulator"],
                L["nav_predictions"],L["nav_data"],L["nav_advisor"],
                L["nav_game"],L["nav_about"],L["nav_settings"]]
    # Ensure stored nav is in current language's options
    if st.session_state["nav"] not in nav_opts:
        st.session_state["nav"] = nav_opts[0]

    nav = st.radio("nav", nav_opts,
                   index=nav_opts.index(st.session_state["nav"]),
                   label_visibility="collapsed", key="nav_radio")
    st.session_state["nav"] = nav

    st.markdown("<div class='mansa-divider'></div>", unsafe_allow_html=True)

    # Quick settings
    unit_list = list(UNITS.keys())
    st.session_state["unit"] = st.selectbox(
        L["weight_unit"], unit_list, index=unit_list.index(st.session_state["unit"]))

    pur_list = list(PURITIES.keys())
    idx_p = pur_list.index(st.session_state["purity"]) if st.session_state["purity"] in pur_list else 2
    st.session_state["purity"] = st.selectbox(L["purity"], pur_list, index=idx_p)

    theme_list = list(THEMES.keys())
    new_theme  = st.selectbox(L["theme"], theme_list,
                              index=theme_list.index(st.session_state["theme"]))
    if new_theme != st.session_state["theme"]:
        st.session_state["theme"] = new_theme
        st.rerun()

    st.session_state["auto_refresh"] = st.checkbox(
        L["auto_refresh"], st.session_state["auto_refresh"])

    st.markdown("<div class='mansa-divider'></div>", unsafe_allow_html=True)
    ts = datetime.datetime.now().strftime("%H:%M:%S")

    # Mini gold sparkline in sidebar
    try:
        _sb_df = fetch_history("1mo","GC=F")
        if not _sb_df.empty:
            _sb_cl = find_col(_sb_df, ["Close","Close_GC=F"])
            _sb_dt = find_col(_sb_df, ["Date","Datetime"])
            if _sb_cl and _sb_dt:
                import plotly.graph_objects as _pgo
                _sb_fig = _pgo.Figure(_pgo.Scatter(
                    x=_sb_df[_sb_dt], y=_sb_df[_sb_cl],
                    line=dict(color=C2["gold"], width=2),
                    fill="tozeroy", fillcolor=rgba(C2["gold_dark"], 0.18),
                ))
                _sb_fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    height=70, margin=dict(l=0,r=0,t=0,b=0),
                    xaxis=dict(visible=False), yaxis=dict(visible=False),
                    showlegend=False,
                )
                st.plotly_chart(_sb_fig, use_container_width=True, config={"displayModeBar":False})
    except Exception:
        pass

    st.markdown(f"""
    <div style='text-align:center;'>
      <span class='live-badge'><span class='live-dot'></span>
        <span class='live-text'>{L['live']} · {ts}</span></span>
    </div>
    <p style='text-align:center;font-family:{C['font_h']},serif;font-size:8px;
              color:{C2['dim']};margin-top:.8rem;letter-spacing:.1em;'>
      Yahoo Finance · ~15 min<br>{L['not_financial']}
    </p>""", unsafe_allow_html=True)

if st.session_state["auto_refresh"]:
    time.sleep(1); st.rerun()

# ── Shared live values ────────────────────────────────────────────────────────
live      = fetch_live()
g_ref     = live["gold"]["price"] if live["gold"]["price"] > 0 else _FALLBACK["gold"][0]
unit_cfg  = UNITS[st.session_state["unit"]]
pur_cfg   = PURITIES[st.session_state["purity"]]
U_FACTOR  = unit_cfg["factor"]
P_MULT    = pur_cfg["mult"]
U_SYM     = unit_cfg["symbol"]
P_LABEL   = pur_cfg["label"]
PM        = MARKETS[st.session_state["primary_mkt"]]
pm_price, pm_fx = mkt_price(g_ref, PM, st.session_state["purity"])
pm_change = live["gold"]["change"] * P_MULT * PM["unit_factor_from_oz"] * pm_fx
pm_col    = C["green"] if pm_change >= 0 else C["red"]
pm_arr    = "▲" if pm_change >= 0 else "▼"
tomorrow  = (datetime.date.today() + datetime.timedelta(days=1)).strftime("%d %b %Y")

# ── Page header helper ────────────────────────────────────────────────────────
def ph(title, sub=""):
    rtl = "direction:rtl;text-align:right;" if L["dir"]=="rtl" else ""
    st.markdown(f"""
    <h1 style='font-family:{C['font_h']},serif;font-size:26px;font-weight:900;
               color:{C['gold_pale']};letter-spacing:.06em;margin-bottom:2px;{rtl}'>{title}</h1>
    <p style='font-family:{C['font_b']},serif;font-size:14px;font-style:italic;
              color:{C['muted']};{rtl}'>{sub}</p>""", unsafe_allow_html=True)
    st.markdown("<div class='mansa-divider'></div>", unsafe_allow_html=True)

def stat_card(label, value, sub="", col_override=None):
    vc = col_override or C["gold_pale"]
    return f"""
    <div class='stat-card'>
      <div class='stat-label'>{label}</div>
      <div class='stat-value' style='color:{vc};'>{value}</div>
      {"<div style='font-size:11px;color:"+C['dim']+"';>"+sub+"</div>" if sub else ""}
    </div>"""

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════════
if nav == L["nav_dashboard"]:
    ph(f"{C['brand']}  {L['app_name']} · {L['gold_intelligence']}", L["real_time"])

    # ── Live status + refresh ─────────────────────────────────────────────────
    is_live_data = live["gold"].get("live", True) and live["gold"]["price"] > 0
    use_ar_dash  = st.session_state["lang"].startswith("ال") or st.session_state["lang"].startswith("اردو")
    db_c1, db_c2, db_c3 = st.columns([4, 2, 1])
    with db_c1:
        if not is_live_data:
            st.warning(
                "⚠️ تعذّر جلب الأسعار الحية — تُعرض أسعار احتياطية. اضغط 🔄 للمحاولة مجدداً."
                if use_ar_dash else
                "⚠️ Live prices unavailable — showing fallback values. Press 🔄 to retry."
            )
        else:
            st.markdown(f"""<div style='font-size:11px;color:{C['green']};'>
              🟢 {"أسعار مباشرة" if use_ar_dash else "Live prices"} ·
              {datetime.datetime.now().strftime('%H:%M:%S')} UTC
            </div>""", unsafe_allow_html=True)
    with db_c2:
        st.markdown(f"<div style='font-size:10px;color:{C['dim']};padding-top:4px;'>Yahoo Finance · ~15 min delay</div>",
                    unsafe_allow_html=True)
    with db_c3:
        if st.button("🔄", key="dash_refresh_btn",
                     help="Refresh prices" if not use_ar_dash else "تحديث الأسعار"):
            fetch_live.clear()
            fetch_stock.clear()
            st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Hero ──────────────────────────────────────────────────────────────────
    h1, h2 = st.columns([3,2], gap="medium")
    with h1:
        gold_chg_col = C["green"] if live["gold"]["change"]>=0 else C["red"]
        gold_arr     = "▲" if live["gold"]["change"]>=0 else "▼"
        st.markdown(f"""
        <div class='hero-wrap'>
          <div class='stat-label'>{PM['flag']} {st.session_state['primary_mkt']} · {L['primary_market']}</div>
          <div class='hero-price'>{pm_price:,.3f}<span class='hero-unit'>{PM['currency']} / {PM['unit_label']}</span></div>
          <div class='hero-change' style='color:{pm_col};'>
            {pm_arr} {abs(pm_change):,.4f} ({live['gold']['pct']:+.2f}%)
          </div>
          <div style='margin-top:10px;'>
            <span class='purity-badge'>{P_LABEL} · {pur_cfg['fine']}‰</span>
            <span class='purity-badge'>{U_SYM}</span>
          </div>
          <div class='hero-meta'>{datetime.datetime.now().strftime('%d %b %Y · %H:%M')} UTC</div>
          <div style='margin-top:8px;'>
            <span style='font-family:{C['font_m']},monospace;font-size:10px;
                         color:{"#52B788" if live["gold"].get("live",True) else "#C9960C"};'>
              {"🟢 Live" if live["gold"].get("live",True) else "🟡 Fallback prices — click refresh if zero"}
            </span>
          </div>
        </div>""", unsafe_allow_html=True)
    with h2:
        spot_unit = g_ref * U_FACTOR * P_MULT
        st.markdown(f"""
        <div class='hero-wrap' style='height:100%;'>
          <div class='stat-label'>🌐 {L['spot_price']} · XAU/USD</div>
          <div class='hero-price' style='font-size:40px;'>${g_ref:,.2f}<span class='hero-unit'>USD/oz</span></div>
          <div class='hero-change' style='color:{gold_chg_col};font-size:13px;'>
            {gold_arr} ${abs(live['gold']['change']):,.2f} ({live['gold']['pct']:+.2f}%)
          </div>
          <div style='margin-top:12px;'>
            <div class='stat-label' style='margin-bottom:4px;'>{P_LABEL} · {U_SYM}</div>
            <div style='font-family:{C['font_m']},monospace;font-size:22px;color:{C['gold_hi']};'>
              ${spot_unit:,.5f}
            </div>
          </div>
          <div class='hero-meta'>24K ref: ${g_ref:,.2f} / oz t</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Live direct values strip (commodities) ────────────────────────────────
    st.markdown(f"<div class='section-label'>{L['market_overview']}</div>", unsafe_allow_html=True)
    strip_data = [
        ("Silver",     live["silver"], "$", "/oz"),
        ("Crude Oil",  live["oil"],    "$", "/bbl"),
        ("DXY",        live["dxy"],    "",  ""),
        ("VIX",        live["vix"],    "",  ""),
        ("US 10Y",     live["us10y"],  "",  "%"),
        ("Platinum",   live["plat"],   "$", "/oz"),
    ]
    scols = st.columns(len(strip_data))
    for col, (name, d, pfx, sfx) in zip(scols, strip_data):
        p   = d["price"]
        pct = d["pct"]
        ch  = d["change"]
        c2  = C["green"] if ch>=0 else C["red"]
        arr = "▲" if ch>=0 else "▼"
        with col:
            st.markdown(f"""
            <div class='ticker-item'>
              <div class='ticker-name'>{name}</div>
              <div class='ticker-price'>{pfx}{p:,.2f}{sfx}</div>
              <div class='ticker-chg' style='color:{c2};'>{arr} {pct:+.2f}%</div>
            </div>""", unsafe_allow_html=True)

    # ── Stocks strip ──────────────────────────────────────────────────────────
    act_stks = st.session_state.get("active_stocks",[])
    if act_stks:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f"<div class='section-label'>{L['stocks_indices']}</div>", unsafe_allow_html=True)
        stk_cols = st.columns(min(len(act_stks),7))
        for i, sn in enumerate(act_stks[:7]):
            sym = STOCK_OPTIONS.get(sn, sn)
            sd  = fetch_stock(sym)
            c2  = C["green"] if sd["change"]>=0 else C["red"]
            arr = "▲" if sd["change"]>=0 else "▼"
            with stk_cols[i]:
                st.markdown(f"""
                <div class='ticker-item'>
                  <div class='ticker-name'>{sn}</div>
                  <div class='ticker-price'>${sd['price']:,.2f}</div>
                  <div class='ticker-chg' style='color:{c2};'>{arr} {sd['pct']:+.2f}%</div>
                </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Compact live market table (Investing.com style) ───────────────────────
    st.markdown(f"<div class='section-label'>{'📊 جدول الأسعار المباشرة' if use_ar_dash else '📊 Live Market Snapshot'}</div>", unsafe_allow_html=True)
    mkt_table_rows = [
        ("XAU/USD — Gold",   live["gold"],   "$", "/oz",   "🥇"),
        ("XAG/USD — Silver", live["silver"], "$", "/oz",   "🪙"),
        ("WTI Crude Oil",    live["oil"],    "$", "/bbl",  "🛢️"),
        ("S&P 500",          live["spx"],    "",  "pts",   "📈"),
        ("USD Index (DXY)",  live["dxy"],    "",  "",      "💵"),
        ("VIX Fear Index",   live["vix"],    "",  "",      "😨"),
        ("US 10Y Yield",     live["us10y"],  "",  "%",     "🏦"),
        ("Bitcoin",          live["btc"],    "$", "",      "₿"),
        ("Platinum",         live["plat"],   "$", "/oz",   "⬡"),
    ]
    tbl_html = f"""
    <table style='width:100%;border-collapse:collapse;font-family:{C['font_m']},monospace;font-size:13px;'>
      <thead>
        <tr style='border-bottom:1px solid {C['border2']};'>
          <th style='text-align:left;padding:8px 10px;font-family:{C['font_h']},serif;font-size:9px;
                     letter-spacing:.2em;color:{C['muted']};font-weight:600;'>
            {'الأصل' if use_ar_dash else 'ASSET'}
          </th>
          <th style='text-align:right;padding:8px 10px;font-family:{C['font_h']},serif;font-size:9px;
                     letter-spacing:.2em;color:{C['muted']};font-weight:600;'>
            {'السعر' if use_ar_dash else 'PRICE'}
          </th>
          <th style='text-align:right;padding:8px 10px;font-family:{C['font_h']},serif;font-size:9px;
                     letter-spacing:.2em;color:{C['muted']};font-weight:600;'>
            {'التغيير' if use_ar_dash else 'CHANGE'}
          </th>
          <th style='text-align:right;padding:8px 10px;font-family:{C['font_h']},serif;font-size:9px;
                     letter-spacing:.2em;color:{C['muted']};font-weight:600;'>
            {'%' if use_ar_dash else '% CHG'}
          </th>
          <th style='text-align:center;padding:8px 10px;font-family:{C['font_h']},serif;font-size:9px;
                     letter-spacing:.2em;color:{C['muted']};font-weight:600;'>
            {'حالة' if use_ar_dash else 'STATUS'}
          </th>
        </tr>
      </thead>
      <tbody>"""
    for name, d, pfx, sfx, icon in mkt_table_rows:
        p   = d["price"]
        ch  = d["change"]
        pct = d["pct"]
        is_lv = d.get("live", True)
        ch_col  = C["green"] if ch >= 0 else C["red"]
        arr     = "▲" if ch >= 0 else "▼"
        bar_w   = min(abs(pct) * 8, 100)
        bar_col = C["green"] if ch >= 0 else C["red"]
        status_badge = (f"<span style='color:{C['green']};font-size:9px;'>🟢 Live</span>"
                        if is_lv else
                        f"<span style='color:{C['gold']};font-size:9px;'>🟡 Est.</span>")
        tbl_html += f"""
        <tr style='border-bottom:1px solid {C['border']}22;transition:background .15s;'
            onmouseover="this.style.background='{C['card2']}'"
            onmouseout="this.style.background='transparent'">
          <td style='padding:10px 10px;color:{C['text']};'>
            <span style='font-size:16px;margin-right:8px;'>{icon}</span>{name}
          </td>
          <td style='text-align:right;padding:10px 10px;color:{C['gold_pale']};font-weight:700;font-size:15px;'>
            {pfx}{p:,.3f}{sfx}
          </td>
          <td style='text-align:right;padding:10px 10px;color:{ch_col};'>
            {arr} {pfx}{abs(ch):,.3f}
          </td>
          <td style='text-align:right;padding:10px 10px;'>
            <div style='display:flex;align-items:center;justify-content:flex-end;gap:6px;'>
              <div style='width:50px;height:4px;background:{C['border']};border-radius:2px;'>
                <div style='width:{bar_w:.0f}%;height:100%;background:{bar_col};border-radius:2px;'></div>
              </div>
              <span style='color:{ch_col};min-width:52px;text-align:right;'>{pct:+.2f}%</span>
            </div>
          </td>
          <td style='text-align:center;padding:10px 10px;'>{status_badge}</td>
        </tr>"""
    tbl_html += "</tbody></table>"
    st.markdown(f"<div style='background:{C['card2']};border:1px solid {C['border2']};border-radius:6px;overflow:hidden;'>{tbl_html}</div>", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── All purities table ────────────────────────────────────────────────────
    if st.session_state.get("show_purity_table", True):
        st.markdown(f"<div class='section-label'>{L['all_purities']} · {st.session_state['primary_mkt']} · {PM['unit_label']}</div>", unsafe_allow_html=True)
        pcols = st.columns(4)
        for idx,(pur_name, pc) in enumerate(PURITIES.items()):
            pp,_ = mkt_price(g_ref, PM, pur_name)
            is_sel = pur_name == st.session_state["purity"]
            bc = C["gold"] if is_sel else C["border"]
            badge = "<span class='purity-badge'>✓</span>" if is_sel else ""
            with pcols[idx%4]:
                st.markdown(f"""
                <div class='stat-card' style='border-color:{bc};'>
                  <div class='stat-label'>{pc['label']} · {pc['fine']}‰</div>
                  <div class='stat-value' style='font-size:16px;'>{pp:,.3f}
                    <span style='font-size:11px;color:{C['muted']};'>{PM['currency']}</span>
                  </div>
                  <div style='font-size:11px;color:{C['dim']};'>/ {PM['unit_label']} {badge}</div>
                </div>""", unsafe_allow_html=True)

    # ── 52-week stats ─────────────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(f"<div class='section-label'>{L['key_stats']} (24K · USD)</div>", unsafe_allow_html=True)
    df1y = fetch_history("1y","GC=F")
    kc = st.columns(6)
    if not df1y.empty:
        cc = find_col(df1y,["Close","Close_GC=F"])
        if cc:
            hi52  = df1y[cc].max()
            lo52  = df1y[cc].min()
            av52  = df1y[cc].mean()
            ytd   = (df1y[cc].iloc[-1]/df1y[cc].iloc[0]-1)*100
            gsr   = g_ref/live["silver"]["price"] if live["silver"]["price"] else 0
            gor   = g_ref/live["oil"]["price"]    if live["oil"]["price"]    else 0
            for col,lbl,val in [
                (kc[0],L["wk52_high"],  f"${hi52:,.0f}"),
                (kc[1],L["wk52_low"],   f"${lo52:,.0f}"),
                (kc[2],L["wk52_avg"],   f"${av52:,.0f}"),
                (kc[3],L["ytd_return"], f"{ytd:+.1f}%"),
                (kc[4],L["gold_silver"],f"{gsr:.1f}×"),
                (kc[5],L["gold_oil"],   f"{gor:.1f}×"),
            ]:
                with col:
                    st.markdown(f"""
                    <div class='stat-card' style='text-align:center;'>
                      <div class='stat-label'>{lbl}</div>
                      <div class='stat-value' style='font-size:15px;'>{val}</div>
                    </div>""", unsafe_allow_html=True)

    # ── Investing.com-style live ticker widgets ──────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    use_ar_dsh = st.session_state["lang"].startswith("ال") or st.session_state["lang"].startswith("اردو")
    st.markdown(
        f"<div class='section-label'>{'📡 أسعار مباشرة · مصدر: Investing.com' if use_ar_dsh else '📡 Live Prices · Source: Investing.com'}</div>",
        unsafe_allow_html=True
    )

    # Investing.com embeds — official public widget scripts
    # Gold spot widget (XAU/USD)
    investing_widgets_html = """
<div style="display:flex;flex-wrap:wrap;gap:8px;justify-content:flex-start;">

  <!-- XAU/USD Gold -->
  <div style="min-width:160px;">
    <div id="inv_xauusd"></div>
    <script type="text/javascript"
      src="https://sslc1.investing.com/c/chd/m/xauusd.js"
      async></script>
  </div>

  <!-- XAG/USD Silver -->
  <div style="min-width:160px;">
    <div id="inv_xagusd"></div>
    <script type="text/javascript"
      src="https://sslc1.investing.com/c/chd/m/xagusd.js"
      async></script>
  </div>

  <!-- Crude Oil WTI -->
  <div style="min-width:160px;">
    <div id="inv_crudeOil"></div>
    <script type="text/javascript"
      src="https://sslc1.investing.com/c/chd/m/8985.js"
      async></script>
  </div>

  <!-- S&P 500 -->
  <div style="min-width:160px;">
    <div id="inv_spx"></div>
    <script type="text/javascript"
      src="https://sslc1.investing.com/c/chd/m/166.js"
      async></script>
  </div>

  <!-- EUR/USD -->
  <div style="min-width:160px;">
    <div id="inv_eurusd"></div>
    <script type="text/javascript"
      src="https://sslc1.investing.com/c/chd/m/eurusd.js"
      async></script>
  </div>

  <!-- USD/JPY -->
  <div style="min-width:160px;">
    <div id="inv_usdjpy"></div>
    <script type="text/javascript"
      src="https://sslc1.investing.com/c/chd/m/usdjpy.js"
      async></script>
  </div>

</div>

<!-- Investing.com Attribution (required by their terms) -->
<div style="font-size:10px;color:#555;margin-top:6px;">
  Powered by <a href="https://www.investing.com" target="_blank"
  style="color:#C9960C;text-decoration:none;">Investing.com</a>
</div>
"""
    st.components.v1.html(investing_widgets_html, height=130, scrolling=False)

    # ── Investing.com Gold Cross-Rates table widget ───────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        f"<div class='section-label'>{'📊 جدول الأسعار من Investing.com' if use_ar_dsh else '📊 Gold Cross-Rates Table · Investing.com'}</div>",
        unsafe_allow_html=True
    )
    investing_table_html = """
<script type="text/javascript">
  var widget_table = new Investing.widgets.crossRates({
    "pid": "chart_xauusd",
    "curr": ["XAU/USD","XAU/EUR","XAU/GBP","XAU/JPY","XAU/SAR","XAU/AED","XAU/EGP"],
    "defaultPair": "XAU/USD",
    "cols": ["name","bid","ask","high","low","chg","chgPer"],
    "theme": "dark",
    "landingUrl": "https://www.investing.com/currencies/xau-usd"
  });
</script>
<script type="text/javascript"
  src="https://sslc1.investing.com/c/chd/m/currencies_cross_rates.js"
  async></script>
<div style="font-size:10px;color:#555;margin-top:4px;">
  Data via <a href="https://www.investing.com/currencies/gold" target="_blank"
  style="color:#C9960C;text-decoration:none;">Investing.com</a> ·
  <span style="color:#777;">~15 min delay</span>
</div>
"""
    st.components.v1.html(investing_table_html, height=220, scrolling=False)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: MARKETS
# ═══════════════════════════════════════════════════════════════════════════════
elif nav == L["nav_markets"]:
    ph(L["nav_markets"], f"{P_LABEL} · {PM['unit_label']}")

    arab_flags  = {"🇯🇴","🇸🇦","🇦🇪","🇪🇬","🇰🇼","🇶🇦","🇧🇭","🇴🇲","🇱🇧","🇮🇶","🇹🇷"}
    arab_mkts   = {k:v for k,v in MARKETS.items() if v["flag"] in arab_flags}
    global_mkts = {k:v for k,v in MARKETS.items() if k not in arab_mkts}

    def render_grid(mkt_dict, ncols=3):
        active = st.session_state["active_mkts"]
        keys   = [k for k in mkt_dict if k in active]
        if not keys:
            st.info("—"); return
        for row_keys in [keys[i:i+ncols] for i in range(0,len(keys),ncols)]:
            cols_r = st.columns(ncols)
            for col_r, mk in zip(cols_r, row_keys):
                m   = MARKETS[mk]
                mp, mfx = mkt_price(g_ref, m, st.session_state["purity"])
                mp_chg  = live["gold"]["change"] * P_MULT * m["unit_factor_from_oz"] * mfx
                mc  = C["green"] if mp_chg>=0 else C["red"]
                ma  = "▲" if mp_chg>=0 else "▼"
                r24,_ = mkt_price(g_ref, m, "24K — 999.9")
                is_pm = mk == st.session_state["primary_mkt"]
                bs    = f"border-color:{C['gold']};" if is_pm else ""
                pb    = f"<span class='purity-badge'>✦</span>" if is_pm else ""
                with col_r:
                    st.markdown(f"""
                    <div class='mkt-card' style='{bs}'>
                      <div style='display:flex;justify-content:space-between;'>
                        <div><span style='font-size:20px;'>{m['flag']}</span>
                          <div class='mkt-name'>{mk}</div></div>
                        <div>{pb}</div>
                      </div>
                      <div class='mkt-price'>{mp:,.3f}<span class='mkt-unit'>{m['currency']}/{m['unit_label']}</span></div>
                      <div class='mkt-chg' style='color:{mc};'>{ma} {abs(mp_chg):,.4f} ({live['gold']['pct']:+.2f}%)</div>
                      <div style='margin-top:6px;'>
                        <span class='purity-badge'>{P_LABEL}</span>
                        <span style='font-size:9px;color:{C['dim']};'>24K: {r24:,.3f} {m['currency']}</span>
                      </div>
                      <div style='font-size:11px;font-style:italic;color:{C['dim']};margin-top:3px;'>{m['note']}</div>
                    </div>""", unsafe_allow_html=True)

    st.markdown(f"<div class='section-label'>{L['arab_markets']}</div>", unsafe_allow_html=True)
    render_grid(arab_mkts, 3)
    st.markdown(f"<div class='section-label'>{L['intl_markets']}</div>", unsafe_allow_html=True)
    render_grid(global_mkts, 3)

    st.markdown(f"<div class='section-label'>{L['purity_matrix']}</div>", unsafe_allow_html=True)
    act_m = [k for k in st.session_state["active_mkts"] if k in MARKETS]
    rows  = []
    for pn,pc in PURITIES.items():
        row = {"Purity": f"{pc['label']} ({pc['fine']}‰)"}
        for mk in act_m:
            v,_ = mkt_price(g_ref, MARKETS[mk], pn)
            row[f"{MARKETS[mk]['flag']} {mk.split('(')[0].strip()}"] = f"{v:,.2f} {MARKETS[mk]['currency']}"
        rows.append(row)
    if rows: st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: CHARTS
# ═══════════════════════════════════════════════════════════════════════════════
elif nav == L["nav_charts"]:
    ph(L["nav_charts"])
    ca1,ca2,ca3 = st.columns(3)
    with ca1: chart_asset  = st.selectbox("Asset", ["Gold","Silver","Crude Oil","S&P 500","Platinum","Bitcoin"])
    with ca2: chart_period = st.selectbox("Period", ["5d","1mo","3mo","6mo","1y","2y","5y"], index=4)
    with ca3: chart_type   = st.selectbox("Chart Type", ["Candlestick","Line","Area"])

    tm = {"Gold":"GC=F","Silver":"SI=F","Crude Oil":"CL=F","S&P 500":"^GSPC","Platinum":"PL=F","Bitcoin":"BTC-USD"}
    sym   = tm[chart_asset]
    df_ch = fetch_history(chart_period, sym)
    fch   = U_FACTOR*P_MULT if chart_asset=="Gold" else 1.0

    use_ar_ch = st.session_state["lang"].startswith("ال") or st.session_state["lang"].startswith("اردو")

    if not df_ch.empty:
        cl=find_col(df_ch,["Close",f"Close_{sym}"])
        op=find_col(df_ch,["Open",f"Open_{sym}"])
        hi=find_col(df_ch,["High",f"High_{sym}"])
        lo=find_col(df_ch,["Low",f"Low_{sym}"])
        vo=find_col(df_ch,["Volume",f"Volume_{sym}"])
        dt=find_col(df_ch,["Date","Datetime"])
        fig=make_subplots(rows=2,cols=1,shared_xaxes=True,vertical_spacing=.04,row_heights=[.78,.22])
        if chart_type=="Candlestick" and all([op,hi,lo,cl,dt]):
            fig.add_trace(go.Candlestick(x=df_ch[dt],open=df_ch[op]*fch,high=df_ch[hi]*fch,
                low=df_ch[lo]*fch,close=df_ch[cl]*fch,
                increasing_line_color=C["gold"],decreasing_line_color="#884422",
                increasing_fillcolor=C["gold_dark"],decreasing_fillcolor="#331100",name=chart_asset),row=1,col=1)
        elif cl and dt:
            fig.add_trace(go.Scatter(x=df_ch[dt],y=df_ch[cl]*fch,name=chart_asset,
                line=dict(color=C["gold"],width=2),
                fill="tozeroy" if chart_type=="Area" else None,
                fillcolor=rgba(C["gold_dark"],0.2)),row=1,col=1)
        if cl and dt:
            for maw,mac in [(20,"#7B9FD4"),(50,C["gold_hi"]),(200,C["red"])]:
                if len(df_ch)>=maw:
                    df_ch[f"MA{maw}"]=df_ch[cl].rolling(maw).mean()*fch
                    fig.add_trace(go.Scatter(x=df_ch[dt],y=df_ch[f"MA{maw}"],name=f"MA{maw}",
                        line=dict(color=mac,width=1.2,dash="dot"),opacity=.75),row=1,col=1)
        if vo and dt:
            vc2=[C["gold"] if (cl and op and df_ch[cl].iloc[i]>=df_ch[op].iloc[i]) else "#884422" for i in range(len(df_ch))]
            fig.add_trace(go.Bar(x=df_ch[dt],y=df_ch[vo],name="Volume",marker_color=vc2,opacity=.5),row=2,col=1)
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor=C["card"],
            font=dict(color=C["text"],family=C["font_m"],size=10),
            legend=dict(bgcolor=C["card2"],bordercolor=C["border2"],font=dict(size=9)),
            margin=dict(l=0,r=0,t=0,b=0),height=520,xaxis_rangeslider_visible=False)
        for ax in ["xaxis","xaxis2","yaxis","yaxis2"]:
            fig.update_layout(**{ax:dict(gridcolor=C["border2"],color=C["muted"])})
        st.plotly_chart(fig, use_container_width=True)
        if cl and dt:
            v=df_ch[cl]*fch
            s1,s2,s3,s4,s5=st.columns(5)
            for sc,lbl,val in [(s1,"High",f"${v.max():,.2f}"),(s2,"Low",f"${v.min():,.2f}"),
                (s3,"Avg",f"${v.mean():,.2f}"),(s4,"Std",f"${v.std():,.2f}"),
                (s5,"Return",f"{((v.iloc[-1]/v.iloc[0])-1)*100:+.2f}%")]:
                with sc:
                    st.markdown(f"""<div class='stat-card' style='text-align:center;'>
                      <div class='stat-label'>{lbl}</div>
                      <div class='stat-value' style='font-size:13px;'>{val}</div></div>""",
                      unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: SIMULATOR
# ═══════════════════════════════════════════════════════════════════════════════
elif nav == L["nav_simulator"]:
    ph(L["nav_simulator"])
    def safe(d): return round(d["price"],2) if d["price"]>0 else 0.0
    sc1,sc2 = st.columns(2,gap="large")
    with sc1:
        sim_spx=st.number_input("S&P 500",value=safe(live["spx"]),step=10.0,format="%.2f")
        sim_dxy=st.number_input("DXY",value=safe(live["dxy"]),step=0.1,format="%.2f")
        sim_oil=st.number_input("Oil (USD/bbl)",value=safe(live["oil"]),step=1.0,format="%.2f")
        sim_silver=st.number_input("Silver (USD/oz)",value=safe(live["silver"]),step=0.1,format="%.2f")
        sim_vix=st.number_input("VIX",value=safe(live["vix"]),step=0.5,format="%.2f")
    with sc2:
        sim_cpi=st.number_input("CPI",value=314.0,step=1.0,format="%.1f")
        sim_effr=st.number_input("EFFR (%)",value=4.33,step=0.25,format="%.2f")
        sim_real=st.number_input("Real Rate (%)",value=2.0,step=0.1,format="%.2f")
        sim_us10y=st.number_input("US 10Y (%)",value=safe(live["us10y"]),step=0.05,format="%.2f")
        sim_btc=st.number_input("Bitcoin",value=safe(live["btc"]),step=100.0,format="%.0f")
    BL=dict(spx=5500,dxy=104,oil=72,silver=33,vix=17,cpi=310,effr=4.33,real=2.0,us10y=4.3,btc=85000)
    SN=dict(spx=0.08,dxy=-12.5,oil=3.2,silver=55.0,vix=8.5,cpi=4.2,effr=-35.0,real=-28.0,us10y=-18.0,btc=0.003)
    delta=sum([SN["spx"]*(sim_spx-BL["spx"]),SN["dxy"]*(sim_dxy-BL["dxy"]),SN["oil"]*(sim_oil-BL["oil"]),
        SN["silver"]*(sim_silver-BL["silver"]),SN["vix"]*(sim_vix-BL["vix"]),SN["cpi"]*(sim_cpi-BL["cpi"]),
        SN["effr"]*(sim_effr-BL["effr"]),SN["real"]*(sim_real-BL["real"]),SN["us10y"]*(sim_us10y-BL["us10y"]),
        SN["btc"]*(sim_btc-BL["btc"])])
    sim_spot=g_ref+delta; sim_pct=(delta/g_ref)*100
    smc=C["green"] if delta>=0 else C["red"]; sma="▲" if delta>=0 else "▼"
    sim_pm,_=mkt_price(sim_spot,PM,st.session_state["purity"])
    cur_pm,_=mkt_price(g_ref,PM,st.session_state["purity"])
    st.markdown("<br>",unsafe_allow_html=True)
    st.markdown(f"""
    <div class='hero-wrap' style='text-align:center;'>
      <div class='stat-label'>{PM['flag']} Simulated · {st.session_state['primary_mkt']}</div>
      <div class='hero-price'>{sim_pm:,.3f}<span class='hero-unit'>{PM['currency']}/{PM['unit_label']}</span></div>
      <div class='hero-change' style='color:{smc};'>{sma} {abs(sim_pm-cur_pm):,.4f} ({sim_pct:+.2f}%)</div>
      <div class='hero-meta'>Simulated: ${sim_spot:,.2f}/oz · Current: ${g_ref:,.2f}/oz</div>
    </div>""",unsafe_allow_html=True)
    impacts={"S&P 500":SN["spx"]*(sim_spx-BL["spx"]),"DXY":SN["dxy"]*(sim_dxy-BL["dxy"]),
        "Oil":SN["oil"]*(sim_oil-BL["oil"]),"Silver":SN["silver"]*(sim_silver-BL["silver"]),
        "VIX":SN["vix"]*(sim_vix-BL["vix"]),"CPI":SN["cpi"]*(sim_cpi-BL["cpi"]),
        "EFFR":SN["effr"]*(sim_effr-BL["effr"]),"Real Rate":SN["real"]*(sim_real-BL["real"]),
        "US10Y":SN["us10y"]*(sim_us10y-BL["us10y"]),"BTC":SN["btc"]*(sim_btc-BL["btc"])}
    si=sorted(impacts.items(),key=lambda x:abs(x[1]))
    fig_t=go.Figure(go.Bar(y=[i[0] for i in si],x=[i[1] for i in si],orientation="h",
        marker_color=[C["green"] if v>=0 else C["red"] for _,v in si],
        text=[f"${v:+,.1f}" for _,v in si],textposition="outside",
        textfont=dict(family=C["font_m"],size=10,color=C["text"])))
    fig_t.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor=C["card"],
        font=dict(color=C["text"]),height=340,margin=dict(l=0,r=80,t=20,b=0),
        xaxis=dict(gridcolor=C["border2"],color=C["muted"],zeroline=True,zerolinecolor=C["gold_dark"]),
        yaxis=dict(gridcolor=C["border2"],color=C["muted"]))
    st.plotly_chart(fig_t,use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: AI PREDICTIONS  — fully rebuilt
# ═══════════════════════════════════════════════════════════════════════════════
elif nav == L["nav_predictions"]:
    ph(L["nav_predictions"], f"{L['prediction_date']}: {tomorrow}")

    models_dict, r2_scores = load_models()

    # Prediction date banner
    st.markdown(f"""
    <div style='background:{C['card2']};border:1px solid {C['gold']}55;border-radius:5px;
                padding:12px 20px;margin-bottom:1rem;display:flex;justify-content:space-between;align-items:center;'>
      <div>
        <div class='stat-label'>{L['prediction_date']} · {L['tomorrow']}</div>
        <div style='font-family:{C['font_h']},serif;font-size:22px;font-weight:700;
                    color:{C['gold_hi']};'>{tomorrow}</div>
      </div>
      <div style='text-align:right;'>
        <div class='stat-label'>Live Spot Reference</div>
        <div style='font-family:{C['font_m']},monospace;font-size:20px;color:{C['gold_pale']};'>
          ${g_ref:,.2f} <span style='font-size:11px;color:{C['muted']};'>USD / oz t</span>
        </div>
      </div>
    </div>""", unsafe_allow_html=True)

    is_demo = not models_dict
    if is_demo:
        demo_results, demo_r2 = demo_predictions(g_ref)
        results   = demo_results
        r2_scores = demo_r2
        valid     = results.copy()
        st.info(L.get("models_demo_note","⚠️ Showing demo predictions (run train_models.py for real AI predictions)"))
    else:
        # Build features & run all models
        feats  = build_features(g_ref, live)
        results = {}
        for name,(model_obj,mtype) in models_dict.items():
            results[name] = run_prediction(model_obj, mtype, feats)
        valid = {k:v for k,v in results.items() if v is not None}

    # Identify best model by R²
    best_model = None
    if r2_scores:
        r2_valid = {k:r2_scores[k] for k in valid if k in r2_scores}
        if r2_valid:
            best_model = max(r2_valid, key=r2_valid.get)

    if True:  # always show predictions

        # ── Model selector ────────────────────────────────────────────────────
        st.markdown(f"<div class='section-label'>{L['select_model']}</div>", unsafe_allow_html=True)
        sel_col1, sel_col2 = st.columns([2,3])
        with sel_col1:
            model_names_avail = list(valid.keys()) if valid else list(MODEL_FILES.keys())
            default_idx = model_names_avail.index(best_model) if best_model and best_model in model_names_avail else 0
            selected_model = st.selectbox(L["select_model"], model_names_avail,
                                          index=default_idx, label_visibility="collapsed")
        with sel_col2:
            if best_model:
                st.markdown(f"""
                <div style='padding:8px 14px;background:{C['gold']}22;border:1px solid {C['gold']}88;
                            border-radius:4px;display:inline-block;'>
                  <span style='font-family:{C['font_h']},serif;font-size:9px;letter-spacing:.2em;
                               color:{C['gold_hi']};'>⭐ {L['best_model']}: {best_model}
                    {"  (R² = "+f"{r2_scores[best_model]:.4f})" if best_model in r2_scores else ""}
                  </span>
                </div>""", unsafe_allow_html=True)

        # ── Selected model big display ────────────────────────────────────────
        if selected_model in valid:
            sel_pred = valid[selected_model]
            sel_diff = sel_pred - g_ref
            sel_col  = C["green"] if sel_diff>=0 else C["red"]
            sel_arr  = "▲" if sel_diff>=0 else "▼"
            sel_r2   = r2_scores.get(selected_model)

            st.markdown(f"""
            <div class='hero-wrap' style='margin:1rem 0;'>
              <div style='display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:1rem;'>
                <div>
                  <div class='stat-label'>{selected_model} · {tomorrow}</div>
                  <div class='hero-price'>${sel_pred:,.2f}<span class='hero-unit'>USD / oz t</span></div>
                  <div class='hero-change' style='color:{sel_col};'>
                    {sel_arr} ${abs(sel_diff):,.2f} ({sel_diff/g_ref*100:+.2f}% {L['vs_spot']})
                  </div>
                  {"<div class='hero-meta'>R² = "+f"{sel_r2:.4f}</div>" if sel_r2 else ""}
                </div>
                <div style='text-align:right;'>
                  <div class='stat-label' style='margin-bottom:6px;'>{"⭐ "+L['best_model'] if selected_model==best_model else ""}</div>
                  <span class='purity-badge'>{P_LABEL}</span>
                  <span class='purity-badge'>{U_SYM}</span>
                </div>
              </div>
            </div>""", unsafe_allow_html=True)

            # ── Multi-unit multi-currency output ──────────────────────────────
            st.markdown(f"<div class='section-label'>{L['pred_multi_unit']}</div>", unsafe_allow_html=True)

            # Units
            unit_cols = st.columns(len(UNITS))
            for col, (uname, ucfg) in zip(unit_cols, UNITS.items()):
                val = sel_pred * ucfg["factor"] * P_MULT
                with col:
                    st.markdown(f"""
                    <div class='stat-card' style='text-align:center;'>
                      <div class='stat-label'>{ucfg['symbol']}</div>
                      <div class='stat-value' style='font-size:14px;'>${val:,.4f}</div>
                      <div style='font-size:10px;color:{C['dim']};'>{P_LABEL}</div>
                    </div>""", unsafe_allow_html=True)

            # Key currencies (gram 21K)
            st.markdown("<br>", unsafe_allow_html=True)
            key_markets = ["Jordan (JOD)","Saudi Arabia (SAR)","UAE (AED)","Egypt (EGP)",
                           "Kuwait (KWD)","USA (USD)","UK (GBP)","EU (EUR)"]
            mkt_cols = st.columns(4)
            row_idx = 0
            for mk in key_markets:
                if mk not in MARKETS: continue
                m   = MARKETS[mk]
                pp,_ = mkt_price(sel_pred, m, st.session_state["purity"])
                cur_p,_ = mkt_price(g_ref, m, st.session_state["purity"])
                dd   = pp - cur_p
                dc   = C["green"] if dd>=0 else C["red"]
                da   = "▲" if dd>=0 else "▼"
                with mkt_cols[row_idx % 4]:
                    st.markdown(f"""
                    <div class='stat-card'>
                      <div class='stat-label'>{m['flag']} {mk.split('(')[0].strip()}</div>
                      <div class='stat-value' style='font-size:15px;'>{pp:,.3f}
                        <span style='font-size:10px;color:{C['muted']};'>{m['currency']}/{m['unit_label']}</span>
                      </div>
                      <div style='font-family:{C['font_m']},monospace;font-size:10px;color:{dc};margin-top:3px;'>
                        {da} {abs(dd):,.3f} {m['currency']}
                      </div>
                    </div>""", unsafe_allow_html=True)
                row_idx += 1

        # ── All algorithms grid ───────────────────────────────────────────────
        st.markdown(f"<div class='section-label'>{L['algo_predictions']} · USD/oz · {tomorrow}</div>", unsafe_allow_html=True)

        ALGO_INFO = {
            "Linear Regression": {"icon":"📐","desc_ar":"نموذج خطي أساسي · سريع وقابل للتفسير","desc_en":"Linear baseline model · fast & interpretable"},
            "Random Forest":     {"icon":"🌲","desc_ar":"غابة من أشجار القرار · يلتقط الأنماط غير الخطية","desc_en":"Ensemble of decision trees · captures nonlinear patterns"},
            "Gradient Boosting": {"icon":"⚡","desc_ar":"تعزيز متدرج · دقة عالية على البيانات المالية","desc_en":"Sequential boosting · high accuracy on financial data"},
            "XGBoost":           {"icon":"🚀","desc_ar":"تعزيز متدرج محسّن · الأفضل للبيانات الجدولية","desc_en":"Optimized gradient boosting · best for tabular data"},
            "LSTM":              {"icon":"🧠","desc_ar":"شبكة ذاكرة LSTM · تتعلم الاعتماديات الزمنية","desc_en":"LSTM neural net · learns temporal dependencies"},
            "Prophet":           {"icon":"🔮","desc_ar":"نموذج السلاسل الزمنية من Meta · أفضل للتنبؤ المستقبلي","desc_en":"Meta time-series model · best for forward forecasts"},
        }
        use_ar = st.session_state["lang"].startswith("ال") or st.session_state["lang"].startswith("اردو")

        all_names = list(ALGO_INFO.keys())
        for row_start in range(0, len(all_names), 3):
            cols3 = st.columns(3)
            for col, algo_name in zip(cols3, all_names[row_start:row_start+3]):
                pred = results.get(algo_name)
                r2   = r2_scores.get(algo_name)
                info = ALGO_INFO[algo_name]
                desc = info["desc_ar"] if use_ar else info["desc_en"]
                is_best = algo_name == best_model
                is_sel  = algo_name == selected_model

                if pred is not None:
                    diff    = pred - g_ref
                    dc      = C["green"] if diff>=0 else C["red"]
                    da      = "▲" if diff>=0 else "▼"
                    pstr    = f"${pred:,.2f}"
                    dstr    = f"{da} ${abs(diff):,.2f} ({diff/g_ref*100:+.2f}%)"
                    r2str   = f"R² = {r2:.4f}" if r2 else "—"
                    opacity = ""
                else:
                    dc,da   = C["dim"],"—"
                    pstr    = "—"; dstr = "Model not loaded"; r2str = "—"
                    opacity = "opacity:0.45;"

                gold_border = f"border-color:{C['gold_hi']};box-shadow:0 0 10px {C['gold']}44;" if is_best else ""
                sel_border  = f"border-color:{C['gold']};" if is_sel and not is_best else ""
                best_tag    = f"<span class='purity-badge' style='background:{C['gold']}33;'>⭐ Best</span>" if is_best else ""

                with col:
                    st.markdown(f"""
                    <div class='pred-card {"pred-best" if is_best else ""}' style='{opacity}{gold_border or sel_border}'>
                      <div style='display:flex;align-items:center;justify-content:space-between;margin-bottom:4px;'>
                        <div style='display:flex;align-items:center;gap:8px;'>
                          <span style='font-size:18px;'>{info['icon']}</span>
                          <div class='pred-algo'>{algo_name}</div>
                        </div>
                        {best_tag}
                      </div>
                      <div class='pred-price'>{pstr}</div>
                      <div class='pred-diff' style='color:{dc};'>{dstr}</div>
                      <div class='pred-r2'>{r2str}</div>
                      <div style='font-family:{C['font_b']},serif;font-size:11px;font-style:italic;
                                  color:{C['dim']};margin-top:8px;border-top:1px solid {C['border']};padding-top:6px;'>
                        {desc}
                      </div>
                    </div>""", unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)

        # ── Consensus summary ─────────────────────────────────────────────────
        if valid:
            vals     = list(valid.values())
            cons     = float(np.mean(vals))
            hi_p     = max(vals); lo_p = min(vals)
            spread   = hi_p - lo_p
            cdiff    = cons - g_ref
            cc       = C["green"] if cdiff>=0 else C["red"]
            ca       = "▲" if cdiff>=0 else "▼"

            st.markdown(f"<div class='section-label'>{L['consensus']}</div>", unsafe_allow_html=True)
            c1,c2,c3,c4 = st.columns(4)
            for col,lbl,val,vc in [
                (c1,L['consensus'],    f"${cons:,.2f}", cc),
                (c2,L['model_high'],   f"${hi_p:,.2f}", C["green"]),
                (c3,L['model_low'],    f"${lo_p:,.2f}", C["red"]),
                (c4,L['spread'],       f"${spread:,.2f}", C["muted"]),
            ]:
                with col:
                    st.markdown(f"""<div class='stat-card' style='text-align:center;'>
                      <div class='stat-label'>{lbl}</div>
                      <div class='stat-value' style='font-size:20px;color:{vc};'>{val}</div>
                    </div>""", unsafe_allow_html=True)

            st.markdown(f"""
            <div style='background:{C['card2']};border:1px solid {C['border2']};border-radius:5px;
                        padding:14px 20px;margin-top:10px;'>
              <div class='stat-label' style='margin-bottom:8px;'>{L['consensus']} {L['vs_spot']}</div>
              <div style='font-family:{C['font_m']},monospace;font-size:20px;color:{cc};'>
                {ca} ${abs(cdiff):,.2f} &nbsp;
                <span style='font-size:13px;'>({cdiff/g_ref*100:+.2f}% · spot ${g_ref:,.2f})</span>
              </div>
              <div style='font-size:11px;font-style:italic;color:{C['dim']};margin-top:6px;'>
                {len(vals)} / {len(MODEL_FILES)} models · {L['disclaimer']}
              </div>
            </div>""", unsafe_allow_html=True)

        # ── R² chart ──────────────────────────────────────────────────────────
        if r2_scores:
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown(f"<div class='section-label'>{L['r2_scores']}</div>", unsafe_allow_html=True)
            rn = list(r2_scores.keys()); rv = [r2_scores[n] for n in rn]
            bc_list = [C["gold_hi"] if n==best_model else C["gold_dark"] for n in rn]
            fig_r = go.Figure(go.Bar(x=rn,y=rv,marker_color=bc_list,
                text=[f"{v:.4f}" for v in rv],textposition="outside",
                textfont=dict(family=C["font_m"],size=10,color=C["text"])))
            fig_r.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor=C["card"],
                font=dict(color=C["text"],family=C["font_m"],size=10),
                yaxis=dict(range=[0,1.05],gridcolor=C["border2"],color=C["muted"]),
                xaxis=dict(gridcolor=C["border2"],color=C["muted"]),
                height=300,margin=dict(l=0,r=0,t=20,b=0))
            st.plotly_chart(fig_r, use_container_width=True)

        # ── Prophet chart ─────────────────────────────────────────────────────
        if "Prophet" in models_dict:
            st.markdown(f"<div class='section-label'>{L['prophet_forecast']}</div>", unsafe_allow_html=True)
            tdf = load_csv()
            if not tdf.empty and "Gold_Price" in tdf.columns:
                pm_obj = models_dict["Prophet"][0]
                future = pm_obj.make_future_dataframe(periods=30)
                fc     = pm_obj.predict(future)
                hist   = tdf[["Date","Gold_Price"]].dropna().tail(500)
                fig_f  = go.Figure()
                fig_f.add_trace(go.Scatter(x=hist["Date"],y=hist["Gold_Price"],
                    name="Historical",line=dict(color=C["gold"],width=2)))
                fig_f.add_trace(go.Scatter(x=fc["ds"],y=fc["yhat"],
                    name="Forecast",line=dict(color=C["blue"],width=2,dash="dash")))
                fig_f.add_traces([
                    go.Scatter(x=fc["ds"],y=fc["yhat_upper"],fill=None,mode="lines",
                        line=dict(color=C["blue"],width=0),showlegend=False),
                    go.Scatter(x=fc["ds"],y=fc["yhat_lower"],fill="tonexty",mode="lines",
                        line=dict(color=C["blue"],width=0),name="Confidence",
                        fillcolor=rgba(C["blue"],0.2)),
                ])
                fig_f.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor=C["card"],
                    font=dict(color=C["text"],family=C["font_m"],size=10),
                    yaxis_title="Gold Price (USD)",hovermode="x unified",height=420,
                    margin=dict(l=0,r=0,t=0,b=0),
                    legend=dict(bgcolor=C["card2"],bordercolor=C["border2"],font=dict(size=9)),
                    xaxis=dict(gridcolor=C["border2"],color=C["muted"]),
                    yaxis=dict(gridcolor=C["border2"],color=C["muted"]))
                st.plotly_chart(fig_f, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: DATA EXPLORER
# ═══════════════════════════════════════════════════════════════════════════════
elif nav == L["nav_data"]:
    use_ar_d = st.session_state["lang"].startswith("ال") or st.session_state["lang"].startswith("اردو")

    ph(L["data_explorer"], L["training_data"])

    # ── Session state for live data ───────────────────────────────────────────
    if "data_tdf"         not in st.session_state: st.session_state["data_tdf"]         = None
    if "data_last_update" not in st.session_state: st.session_state["data_last_update"]  = None
    if "data_n_new"       not in st.session_state: st.session_state["data_n_new"]        = 0
    if "data_updating"    not in st.session_state: st.session_state["data_updating"]     = False
    if "data_auto_update" not in st.session_state: st.session_state["data_auto_update"]  = True

    # ── Load base data (cached) ───────────────────────────────────────────────
    base_tdf = load_csv()

    # Use session-cached updated version if available, otherwise use base
    tdf = st.session_state["data_tdf"] if st.session_state["data_tdf"] is not None else base_tdf

    if tdf.empty:
        st.warning(L["not_found_data"])
    else:
        # ── Update status bar ─────────────────────────────────────────────────
        last_data_date  = tdf["Date"].max() if "Date" in tdf.columns else None
        today_dt        = pd.Timestamp(datetime.date.today())
        days_behind     = (today_dt - last_data_date).days if last_data_date is not None else 999
        is_stale        = days_behind > 1

        status_col   = C["red"] if days_behind > 7 else (C["gold"] if is_stale else C["green"])
        status_icon  = "🔴" if days_behind > 7 else ("🟡" if is_stale else "🟢")
        last_upd_str = st.session_state["data_last_update"].strftime("%d %b %Y %H:%M") if st.session_state["data_last_update"] else ("—")

        # Top control row
        ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([3,2,2,1])
        with ctrl1:
            st.markdown(f"""
            <div style='background:{C['card2']};border:1px solid {status_col}55;border-radius:5px;
                        padding:10px 16px;display:flex;align-items:center;gap:10px;'>
              <span style='font-size:20px;'>{status_icon}</span>
              <div>
                <div style='font-family:{C['font_m']},monospace;font-size:11px;color:{status_col};'>
                  {'آخر بيانات:' if use_ar_d else 'Data up to:'}
                  <b>{last_data_date.strftime('%d %b %Y') if last_data_date else '—'}</b>
                  {'  ·  متأخر ' + str(days_behind) + ' يوم' if is_stale else '  ·  محدّث ✓' if not is_stale else ''}
                  {'  ·  ' + str(days_behind) + ' days behind' if is_stale and not use_ar_d else '  ·  Up to date ✓' if not is_stale and not use_ar_d else ''}
                </div>
                <div style='font-size:10px;color:{C['dim']};margin-top:2px;'>
                  {'آخر تحديث:' if use_ar_d else 'Last synced:'} {last_upd_str}
                  {'  ·  ' + str(st.session_state['data_n_new']) + (' سطر جديد أُضيف' if use_ar_d else ' new rows added') if st.session_state['data_n_new'] > 0 else ''}
                </div>
              </div>
            </div>""", unsafe_allow_html=True)

        with ctrl2:
            if st.button(
                ("🔄 تحديث البيانات الآن" if use_ar_d else "🔄 Update Now"),
                use_container_width=True, key="data_update_btn"
            ):
                st.session_state["data_updating"] = True
                st.rerun()

        with ctrl3:
            auto_on = st.toggle(
                ("تحديث تلقائي عند الفتح" if use_ar_d else "Auto-update on load"),
                value=st.session_state["data_auto_update"],
                key="data_auto_toggle"
            )
            st.session_state["data_auto_update"] = auto_on

        with ctrl4:
            if st.button(("↩ إعادة" if use_ar_d else "↩ Reset"),
                          use_container_width=True, key="data_reset_btn"):
                st.session_state["data_tdf"]          = None
                st.session_state["data_last_update"]   = None
                st.session_state["data_n_new"]         = 0
                load_csv.clear()   # clear cache
                st.rerun()

        # ── Auto-update on first load if stale and toggle is on ───────────────
        if (st.session_state["data_auto_update"] and is_stale
                and st.session_state["data_last_update"] is None
                and not st.session_state["data_updating"]):
            st.session_state["data_updating"] = True
            st.rerun()

        # ── Run update if flagged ─────────────────────────────────────────────
        if st.session_state["data_updating"]:
            with st.spinner(
                "⏳ جاري جلب البيانات الجديدة من Yahoo Finance..." if use_ar_d
                else "⏳ Fetching new rows from Yahoo Finance..."
            ):
                try:
                    new_rows = fetch_new_rows(last_data_date)
                    if not new_rows.empty:
                        updated_df, n_new = update_csv_with_new_rows(new_rows, tdf)
                        st.session_state["data_tdf"]        = updated_df
                        st.session_state["data_n_new"]      = n_new
                        st.session_state["data_last_update"]= datetime.datetime.now()
                        load_csv.clear()  # clear cache so rest of app also sees new data
                        tdf = updated_df
                        if n_new > 0:
                            st.success(
                                f"✅ {'أُضيف' if use_ar_d else 'Added'} {n_new} "
                                f"{'سطر جديد · البيانات محدّثة حتى' if use_ar_d else 'new rows · Data now up to'} "
                                f"{tdf['Date'].max().strftime('%d %b %Y')}"
                            )
                        else:
                            st.info(
                                "✅ البيانات محدّثة بالفعل ✓" if use_ar_d
                                else "✅ Data is already up to date ✓"
                            )
                    else:
                        st.session_state["data_last_update"] = datetime.datetime.now()
                        st.info(
                            "✅ لا توجد بيانات جديدة. البيانات محدّثة." if use_ar_d
                            else "✅ No new data available. Already up to date."
                        )
                except Exception as ex:
                    st.error(
                        f"{'خطأ أثناء التحديث:' if use_ar_d else 'Update error:'} {str(ex)[:200]}"
                    )
                finally:
                    st.session_state["data_updating"] = False

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Summary stat cards ────────────────────────────────────────────────
        s1,s2,s3,s4 = st.columns(4)
        for col,lbl,val in [
            (s1, L["total_rows"],  f"{len(tdf):,}"),
            (s2, L["features"],    str(len(tdf.columns))),
            (s3, L["from_date"],   tdf["Date"].min().strftime("%d %b %Y") if "Date" in tdf.columns else "—"),
            (s4, L["to_date"],     tdf["Date"].max().strftime("%d %b %Y") if "Date" in tdf.columns else "—"),
        ]:
            with col:
                st.markdown(f"""<div class='stat-card' style='text-align:center;'>
                  <div class='stat-label'>{lbl}</div>
                  <div class='stat-value'>{val}</div></div>""", unsafe_allow_html=True)

        # ── New rows highlight ────────────────────────────────────────────────
        if st.session_state["data_n_new"] > 0:
            recent_n = min(st.session_state["data_n_new"], 10)
            new_slice = tdf.tail(recent_n)
            with st.expander(
                f"🆕 {'آخر' if use_ar_d else 'Latest'} {recent_n} "
                f"{'سطور مضافة' if use_ar_d else 'rows added'}",
                expanded=True
            ):
                show_cols_new = ["Date","Gold_Price","SPX_Close","CPI","EFFR",
                                 "USD_Index","Oil_Price","Silver_Price","VIX","US10Y_Yield"]
                show_cols_new = [c for c in show_cols_new if c in new_slice.columns]
                st.dataframe(
                    new_slice[show_cols_new].style.format({
                        c: "{:,.4f}" for c in show_cols_new if c != "Date"
                    }, na_rep="—"),
                    use_container_width=True, hide_index=True
                )

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Filters ───────────────────────────────────────────────────────────
        dc1,dc2,dc3 = st.columns([2,2,1])
        with dc1:
            yr = st.slider(
                L["filter_year"],
                int(tdf["Date"].dt.year.min()),
                int(tdf["Date"].dt.year.max()),
                (2010, int(tdf["Date"].dt.year.max()))
            ) if "Date" in tdf.columns else (1990, 2025)
        with dc2:
            default_cols = ["Date","Gold_Price","SPX_Close","CPI","EFFR",
                            "USD_Index","Oil_Price","Silver_Price","VIX","US10Y_Yield"]
            default_cols = [c for c in default_cols if c in tdf.columns]
            cs = st.multiselect(L["columns_display"], list(tdf.columns), default=default_cols)
        with dc3:
            nr = st.number_input(L["rows_show"], min_value=10, max_value=500, value=50, step=10)

        filt = tdf.copy()
        if "Date" in tdf.columns:
            filt = filt[(filt["Date"].dt.year >= yr[0]) & (filt["Date"].dt.year <= yr[1])]
        if cs:
            filt = filt[[c for c in cs if c in filt.columns]]

        st.markdown(
            f"<div class='section-label'>{len(filt):,} "
            f"{'صف مرشح' if use_ar_d else 'rows filtered'} / {len(tdf):,} "
            f"{'إجمالي' if use_ar_d else 'total'}</div>",
            unsafe_allow_html=True
        )

        # Style: highlight NaN and newest rows
        display_df = filt.tail(int(nr))
        st.dataframe(display_df, use_container_width=True, hide_index=True)

        # ── Download button ───────────────────────────────────────────────────
        csv_bytes = tdf.to_csv(index=False).encode("utf-8")
        st.download_button(
            label=("⬇️ تنزيل البيانات الكاملة CSV" if use_ar_d else "⬇️ Download Full Dataset CSV"),
            data=csv_bytes,
            file_name=f"mansa_gold_data_{datetime.date.today()}.csv",
            mime="text/csv",
            use_container_width=False,
        )

        # ── Gold price history chart with new data highlighted ────────────────
        if "Date" in tdf.columns and "Gold_Price" in tdf.columns:
            st.markdown(f"<div class='section-label'>{L['gold_history']}</div>", unsafe_allow_html=True)

            fig_h = go.Figure()

            # Historical line (up to the CSV start date before updates)
            hist_end = base_tdf["Date"].max() if not base_tdf.empty else tdf["Date"].max()
            hist_part = tdf[tdf["Date"] <= hist_end]
            new_part  = tdf[tdf["Date"] > hist_end]

            fig_h.add_trace(go.Scatter(
                x=hist_part["Date"], y=hist_part["Gold_Price"],
                name=("بيانات تاريخية" if use_ar_d else "Historical"),
                line=dict(color=C["gold"], width=1.5),
                fill="tozeroy", fillcolor=rgba(C["gold_dark"], 0.13)
            ))

            # Newly fetched rows in a brighter highlighted colour
            if not new_part.empty:
                fig_h.add_trace(go.Scatter(
                    x=new_part["Date"], y=new_part["Gold_Price"],
                    name=("بيانات جديدة ✨" if use_ar_d else "New data ✨"),
                    line=dict(color=C["gold_hi"], width=2.5),
                    mode="lines+markers",
                    marker=dict(size=6, color=C["gold_hi"], symbol="circle"),
                ))

            fig_h.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=C["card"],
                font=dict(color=C["text"], family=C["font_m"], size=10),
                yaxis_title="USD/oz", height=360,
                margin=dict(l=0,r=0,t=0,b=0), hovermode="x unified",
                legend=dict(bgcolor=C["card2"], bordercolor=C["border2"], font=dict(size=9)),
                xaxis=dict(gridcolor=C["border2"], color=C["muted"]),
                yaxis=dict(gridcolor=C["border2"], color=C["muted"]),
            )
            st.plotly_chart(fig_h, use_container_width=True)

        # ── Column sparklines ─────────────────────────────────────────────────
        spark_cols = ["Gold_Price","SPX_Close","Oil_Price","Silver_Price","VIX","USD_Index"]
        spark_cols = [c for c in spark_cols if c in tdf.columns]
        if spark_cols:
            st.markdown(
                f"<div class='section-label'>{'مخططات صغيرة · آخر سنة' if use_ar_d else 'Sparklines · Last 12 months'}</div>",
                unsafe_allow_html=True
            )
            recent_yr = tdf[tdf["Date"] >= (tdf["Date"].max() - pd.Timedelta(days=365))]
            sp_cols_ui = st.columns(len(spark_cols))
            for spc, scol in zip(spark_cols, sp_cols_ui):
                if recent_yr[spc].dropna().empty:
                    continue
                fig_sp = go.Figure(go.Scatter(
                    x=recent_yr["Date"], y=recent_yr[spc],
                    line=dict(color=C["gold"], width=1.5),
                    fill="tozeroy", fillcolor=rgba(C["gold_dark"], 0.15),
                ))
                last_v = recent_yr[spc].dropna().iloc[-1]
                first_v = recent_yr[spc].dropna().iloc[0]
                chg = (last_v - first_v) / first_v * 100 if first_v else 0
                chg_col = C["green"] if chg >= 0 else C["red"]
                fig_sp.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=C["card"],
                    height=90, margin=dict(l=0,r=0,t=0,b=0),
                    xaxis=dict(visible=False), yaxis=dict(visible=False),
                    showlegend=False,
                )
                with scol:
                    st.markdown(f"""
                    <div style='text-align:center;margin-bottom:2px;'>
                      <div class='stat-label'>{spc.replace("_"," ")}</div>
                      <div style='font-family:{C['font_m']},monospace;font-size:13px;color:{C['gold_pale']};'>
                        {last_v:,.2f}
                      </div>
                      <div style='font-family:{C['font_m']},monospace;font-size:10px;color:{chg_col};'>
                        {'+' if chg>=0 else ''}{chg:.1f}% YoY
                      </div>
                    </div>""", unsafe_allow_html=True)
                    st.plotly_chart(fig_sp, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: GOLD ADVISOR  (fully rule-based, zero API needed)
# ═══════════════════════════════════════════════════════════════════════════════
elif nav == L["nav_advisor"]:
    use_ar = st.session_state["lang"].startswith("ال") or st.session_state["lang"].startswith("اردو")

    ph(L.get("chatbot_title","💬 مستشار الذهب الذكي"),
       ("مستشار ذكي يعمل بدون إنترنت أو مفاتيح · يجيب بناءً على بيانات السوق الحية"
        if use_ar else
        "Smart advisor — works offline, no API key needed · answers based on live market data"))

    # ── Session state ─────────────────────────────────────────────────────────
    if "chat_history"    not in st.session_state: st.session_state["chat_history"]    = []
    if "chat_init_done"  not in st.session_state: st.session_state["chat_init_done"]  = False

    # ══════════════════════════════════════════════════════════════════════════
    # RULE ENGINE — generates rich answers from live data, no LLM needed
    # ══════════════════════════════════════════════════════════════════════════
    @st.cache_data(ttl=300)
    def get_ta_advisor():
        df = fetch_history("1y","GC=F")
        if df.empty: return {}
        cl = find_col(df, ["Close","Close_GC=F"])
        if not cl: return {}
        c = df[cl].dropna()
        def safe(fn):
            try: return fn()
            except: return None
        ma20  = safe(lambda: float(c.rolling(20).mean().iloc[-1]))
        ma50  = safe(lambda: float(c.rolling(50).mean().iloc[-1]))
        ma200 = safe(lambda: float(c.rolling(200).mean().iloc[-1]))
        d = c.diff()
        g = d.clip(lower=0).rolling(14).mean()
        l = (-d.clip(upper=0)).rolling(14).mean()
        rsi   = safe(lambda: float(100-(100/(1+g/l.replace(0,1e-9))).iloc[-1]))
        ema12 = c.ewm(span=12,adjust=False).mean()
        ema26 = c.ewm(span=26,adjust=False).mean()
        macd  = safe(lambda: float((ema12-ema26).iloc[-1]))
        sig   = safe(lambda: float((ema12-ema26).ewm(span=9,adjust=False).mean().iloc[-1]))
        bm    = c.rolling(20).mean()
        bs    = c.rolling(20).std()
        bb_u  = safe(lambda: float((bm+2*bs).iloc[-1]))
        bb_l  = safe(lambda: float((bm-2*bs).iloc[-1]))
        hi52  = safe(lambda: float(c.tail(252).max()))
        lo52  = safe(lambda: float(c.tail(252).min()))
        atr   = safe(lambda: float(c.diff().abs().rolling(14).mean().iloc[-1]))
        roc10 = safe(lambda: float(c.pct_change(10).iloc[-1]*100))
        return dict(ma20=ma20,ma50=ma50,ma200=ma200,rsi=rsi,macd=macd,sig=sig,
                    bb_u=bb_u,bb_l=bb_l,hi52=hi52,lo52=lo52,atr=atr,roc10=roc10)

    def advisor_answer(question: str, ta: dict) -> str:
        """
        Pure Python rule engine — no LLM.
        Maps question keywords to rich, data-driven answers in Arabic or English.
        """
        q = question.lower().strip()
        gold   = g_ref
        ch_pct = live["gold"]["pct"]
        dxy    = live["dxy"]["price"]
        dxy_ch = live["dxy"]["pct"]
        vix    = live["vix"]["price"]
        vix_ch = live["vix"]["pct"]
        spx    = live["spx"]["price"]
        spx_ch = live["spx"]["pct"]
        oil    = live["oil"]["price"]
        slv    = live["silver"]["price"]
        us10y  = live["us10y"]["price"]
        rsi    = ta.get("rsi") or 50
        ma50   = ta.get("ma50") or gold
        ma200  = ta.get("ma200") or gold
        macd   = ta.get("macd") or 0
        sig    = ta.get("sig") or 0
        bb_u   = ta.get("bb_u") or gold*1.02
        bb_l   = ta.get("bb_l") or gold*0.98
        hi52   = ta.get("hi52") or gold
        lo52   = ta.get("lo52") or gold
        atr    = ta.get("atr") or gold*0.01
        roc10  = ta.get("roc10") or 0

        # Determine overall signal
        bull_pts = 0; bear_pts = 0
        if gold > ma50:  bull_pts += 1
        else:            bear_pts += 1
        if gold > ma200: bull_pts += 1
        else:            bear_pts += 1
        if rsi < 40:     bull_pts += 1
        elif rsi > 65:   bear_pts += 1
        if macd > sig:   bull_pts += 1
        else:            bear_pts += 1
        if dxy_ch < -0.3:bull_pts += 1
        elif dxy_ch > 0.3:bear_pts += 1
        if vix > 22:     bull_pts += 1
        if spx_ch < -1:  bull_pts += 1
        elif spx_ch > 1: bear_pts += 1

        total_pts  = bull_pts + bear_pts or 1
        bull_pct_v = bull_pts / total_pts * 100
        if bull_pct_v >= 65:  overall = ("STRONG BUY",  "شراء قوي")
        elif bull_pct_v >= 50:overall = ("BUY",         "شراء")
        elif (bear_pts/total_pts*100) >= 65: overall = ("STRONG SELL","بيع قوي")
        elif (bear_pts/total_pts*100) >= 50: overall = ("SELL",       "بيع")
        else:                 overall = ("HOLD",        "احتفاظ")

        sl  = round(gold - 1.5*atr, 2)
        tp1 = round(gold + 1.5*atr, 2)
        tp2 = round(gold + 3.0*atr, 2)
        pm_p, _ = mkt_price(gold, PM, st.session_state["purity"])
        gsr = round(gold/slv, 1) if slv else 0

        # ── keywords → answer ───────────────────────────────────────────────
        # BUY / SELL / SHOULD I
        if any(w in q for w in ["buy","شراء","اشتري","purchase","should i","هل يجب","هل أشتري","متى أشتري","when to buy"]):
            if use_ar:
                return (
                    f"🔍 **تحليل قرار الشراء الآن**\n\n"
                    f"السعر الحالي: **${gold:,.2f}** | الإشارة الكلية: **{overall[1]}**\n\n"
                    f"📊 **المؤشرات الفنية:**\n"
                    f"• RSI(14) = {rsi:.1f} → {'منطقة شراء 🟢' if rsi<40 else 'منطقة ذروة بيع 🔴' if rsi>65 else 'محايد 🟡'}\n"
                    f"• السعر {'فوق' if gold>ma50 else 'تحت'} MA50 (${ma50:,.0f}) → {'اتجاه صاعد 🟢' if gold>ma50 else 'اتجاه هابط 🔴'}\n"
                    f"• السعر {'فوق' if gold>ma200 else 'تحت'} MA200 (${ma200:,.0f}) → {'هيكل صاعد طويل الأمد 🟢' if gold>ma200 else 'هيكل هابط 🔴'}\n"
                    f"• MACD {'فوق' if macd>sig else 'تحت'} خط الإشارة → {'زخم صاعد 🟢' if macd>sig else 'زخم هابط 🔴'}\n"
                    f"• DXY تغير {dxy_ch:+.2f}% → {'يدعم الذهب 🟢' if dxy_ch<-0.3 else 'يضغط على الذهب 🔴' if dxy_ch>0.3 else 'محايد'}\n"
                    f"• VIX = {vix:.1f} → {'خوف مرتفع = طلب على الذهب 🟢' if vix>22 else 'هدوء السوق 🟡'}\n\n"
                    f"🎯 **مستويات الصفقة:**\n"
                    f"• نقطة الدخول: ${gold:,.2f}\n"
                    f"• وقف الخسارة: ${sl:,.2f} (1.5× ATR أسفل)\n"
                    f"• جني أرباح 1: ${tp1:,.2f} | جني أرباح 2: ${tp2:,.2f}\n"
                    f"• نسبة المخاطرة/العائد: 1:1 إلى 1:2\n\n"
                    f"{'✅ الإشارة تشير إلى فرصة شراء — تأكد من إدارة المخاطر.' if 'BUY' in overall[0] else '⚠️ الإشارة محايدة أو هابطة — انتظر تأكيداً أقوى قبل الشراء.'}\n\n"
                    f"⚠️ هذا تحليل تعليمي وليس نصيحة مالية."
                )
            else:
                return (
                    f"🔍 **Buy Decision Analysis**\n\n"
                    f"Current price: **${gold:,.2f}** | Overall signal: **{overall[0]}**\n\n"
                    f"📊 **Technical Indicators:**\n"
                    f"• RSI(14) = {rsi:.1f} → {'Oversold — buy zone 🟢' if rsi<40 else 'Overbought 🔴' if rsi>65 else 'Neutral 🟡'}\n"
                    f"• Price {'above' if gold>ma50 else 'below'} MA50 (${ma50:,.0f}) → {'Uptrend 🟢' if gold>ma50 else 'Downtrend 🔴'}\n"
                    f"• Price {'above' if gold>ma200 else 'below'} MA200 (${ma200:,.0f}) → {'Bullish long-term structure 🟢' if gold>ma200 else 'Bearish structure 🔴'}\n"
                    f"• MACD {'above' if macd>sig else 'below'} signal → {'Bullish momentum 🟢' if macd>sig else 'Bearish momentum 🔴'}\n"
                    f"• DXY change {dxy_ch:+.2f}% → {'Supports gold 🟢' if dxy_ch<-0.3 else 'Headwind for gold 🔴' if dxy_ch>0.3 else 'Neutral'}\n"
                    f"• VIX = {vix:.1f} → {'High fear = safe haven demand 🟢' if vix>22 else 'Calm markets 🟡'}\n\n"
                    f"🎯 **Trade Levels:**\n"
                    f"• Entry: ${gold:,.2f}\n"
                    f"• Stop Loss: ${sl:,.2f} (1.5× ATR below)\n"
                    f"• Take Profit 1: ${tp1:,.2f} | TP2: ${tp2:,.2f}\n"
                    f"• Risk/Reward: 1:1 to 1:2\n\n"
                    f"{'✅ Signal favors a buy — manage your risk carefully.' if 'BUY' in overall[0] else '⚠️ Signal is neutral/bearish — wait for a stronger confirmation before buying.'}\n\n"
                    f"⚠️ Educational analysis only — not financial advice."
                )

        # SELL / SHOULD I SELL
        elif any(w in q for w in ["sell","بيع","أبيع","هل أبيع","when to sell","متى أبيع"]):
            if use_ar:
                return (
                    f"📉 **تحليل قرار البيع**\n\n"
                    f"السعر الحالي: **${gold:,.2f}** | الإشارة: **{overall[1]}**\n\n"
                    f"• RSI = {rsi:.1f} → {'ذروة شراء — مناسب للبيع 🔴' if rsi>68 else 'لم يصل لذروة الشراء بعد 🟢'}\n"
                    f"• السعر من أعلى 52 أسبوع (${hi52:,.0f}): {(hi52-gold)/hi52*100:.1f}% أسفل القمة\n"
                    f"• نطاق بولينجر العلوي: ${bb_u:,.2f} → {'السعر قريب من المقاومة 🔴' if gold > bb_u*0.98 else 'مساحة للصعود 🟢'}\n"
                    f"• DXY تغير {dxy_ch:+.2f}% → {'دولار قوي = ضغط على الذهب 🔴' if dxy_ch>0.4 else 'دولار ضعيف = دعم للذهب 🟢'}\n\n"
                    f"🎯 **مستويات البيع:**\n"
                    f"• مقاومة قريبة: ${bb_u:,.2f} (بولينجر العلوي)\n"
                    f"• أعلى 52 أسبوع: ${hi52:,.0f}\n"
                    f"• نقطة وقف الربح: ${tp1:,.2f}\n\n"
                    f"{'⚠️ مؤشرات تدل على ضغط بيعي — فكر في الخروج أو تقليل المركز.' if 'SELL' in overall[0] else '🟢 لا تزال الإشارة صاعدة — قد يكون من السابق للبيع الآن.'}\n\n"
                    f"⚠️ هذا تحليل تعليمي فقط."
                )
            else:
                return (
                    f"📉 **Sell Decision Analysis**\n\n"
                    f"Current price: **${gold:,.2f}** | Signal: **{overall[0]}**\n\n"
                    f"• RSI = {rsi:.1f} → {'Overbought — consider selling 🔴' if rsi>68 else 'Not overbought yet 🟢'}\n"
                    f"• Distance from 52W high (${hi52:,.0f}): {(hi52-gold)/hi52*100:.1f}% below peak\n"
                    f"• Bollinger Upper Band: ${bb_u:,.2f} → {'Near resistance 🔴' if gold > bb_u*0.98 else 'Room to run 🟢'}\n"
                    f"• DXY change {dxy_ch:+.2f}% → {'Strong dollar = headwind 🔴' if dxy_ch>0.4 else 'Weak dollar = gold support 🟢'}\n\n"
                    f"🎯 **Key Sell Levels:**\n"
                    f"• Near resistance: ${bb_u:,.2f} (Bollinger Upper)\n"
                    f"• 52-week high: ${hi52:,.0f}\n"
                    f"• Profit target: ${tp1:,.2f}\n\n"
                    f"{'⚠️ Bearish signals present — consider reducing position.' if 'SELL' in overall[0] else '🟢 Signal still bullish — may be too early to sell.'}\n\n"
                    f"⚠️ Educational only — not financial advice."
                )

        # PRICE / CURRENT
        elif any(w in q for w in ["price","سعر","كم سعر","كم الذهب","gold price","current","الآن","اليوم","today","now"]):
            if use_ar:
                return (
                    f"💰 **أسعار الذهب الآن — {datetime.datetime.now().strftime('%d %b %Y %H:%M')}**\n\n"
                    f"**السعر الفوري العالمي (24 قيراط):**\n"
                    f"• ${gold:,.2f} دولار / أونصة تروي\n"
                    f"• التغير اليومي: {live['gold']['change']:+.2f}$ ({ch_pct:+.2f}%)\n\n"
                    f"**السعر في سوقك الرئيسي ({st.session_state['primary_mkt']}):**\n"
                    f"• {pm_p:,.3f} {PM['currency']} / {PM['unit_label']}\n"
                    f"• العيار المحدد: {st.session_state['purity'].split('—')[0].strip()}\n\n"
                    f"**أسعار مرجعية (غرام 24 قيراط):**\n"
                    f"• غرام: ${gold/31.1035:,.4f}\n"
                    f"• مثقال (تولة): ${gold/2.6667:,.3f}\n"
                    f"• كيلوغرام: ${gold*32.1507:,.2f}\n\n"
                    f"📊 **السياق:** أعلى 52 أسبوع ${hi52:,.0f} · أدنى 52 أسبوع ${lo52:,.0f}"
                )
            else:
                return (
                    f"💰 **Gold Prices Now — {datetime.datetime.now().strftime('%d %b %Y %H:%M')}**\n\n"
                    f"**Global Spot (24K):**\n"
                    f"• ${gold:,.2f} USD / troy oz\n"
                    f"• Daily change: {live['gold']['change']:+.2f}$ ({ch_pct:+.2f}%)\n\n"
                    f"**Your Primary Market ({st.session_state['primary_mkt']}):**\n"
                    f"• {pm_p:,.3f} {PM['currency']} / {PM['unit_label']}\n"
                    f"• Purity: {st.session_state['purity'].split('—')[0].strip()}\n\n"
                    f"**Reference prices (24K):**\n"
                    f"• Per gram: ${gold/31.1035:,.4f}\n"
                    f"• Per tola: ${gold/2.6667:,.3f}\n"
                    f"• Per kg: ${gold*32.1507:,.2f}\n\n"
                    f"📊 **Context:** 52W High ${hi52:,.0f} · 52W Low ${lo52:,.0f}"
                )

        # RSI
        elif any(w in q for w in ["rsi","مؤشر القوة","قوة نسبية","relative strength"]):
            trend = ("منطقة شراء" if rsi<40 else "ذروة شراء" if rsi>70 else "محايد") if use_ar else \
                    ("Oversold" if rsi<40 else "Overbought" if rsi>70 else "Neutral")
            if use_ar:
                return (f"📐 **مؤشر القوة النسبية RSI (14)**\n\nالقيمة الحالية: **{rsi:.1f}**\nالحالة: **{trend}**\n\n"
                        f"• RSI < 30: ذروة بيع — إشارة شراء قوية\n• RSI 30–50: منطقة ضعف — مراقبة\n"
                        f"• RSI 50–70: منطقة صحية — اتجاه صاعد\n• RSI > 70: ذروة شراء — تحذير من التصحيح\n\n"
                        f"للذهب الآن عند {rsi:.1f}: {'فرصة شراء محتملة 🟢' if rsi<45 else 'تحذير من التصحيح 🔴' if rsi>68 else 'الاتجاه صحي 🟡'}")
            else:
                return (f"📐 **RSI (14) Indicator**\n\nCurrent value: **{rsi:.1f}**\nStatus: **{trend}**\n\n"
                        f"• RSI < 30: Oversold — strong buy signal\n• RSI 30–50: Weak zone — watch\n"
                        f"• RSI 50–70: Healthy — bullish trend\n• RSI > 70: Overbought — correction risk\n\n"
                        f"Gold at RSI {rsi:.1f}: {'Potential buy opportunity 🟢' if rsi<45 else 'Overbought — correction risk 🔴' if rsi>68 else 'Healthy trend 🟡'}")

        # MACD
        elif any(w in q for w in ["macd","ماكد"]):
            cross = ("إيجابي — زخم صاعد 🟢" if macd>sig else "سلبي — زخم هابط 🔴") if use_ar else \
                    ("Positive — bullish momentum 🟢" if macd>sig else "Negative — bearish momentum 🔴")
            if use_ar:
                return (f"📊 **مؤشر MACD**\n\n• MACD: {macd:+.2f}\n• Signal: {sig:+.2f}\n• Histogram: {macd-sig:+.2f}\n\nالحالة: **{cross}**\n\n"
                        f"{'MACD تجاوز خط الإشارة للأعلى = إشارة شراء. انتظر تأكيداً فوق الخط الصفري.' if macd>sig else 'MACD أسفل خط الإشارة = ضغط هبوطي. احذر من مراكز الشراء الجديدة.'}")
            else:
                return (f"📊 **MACD Indicator**\n\n• MACD: {macd:+.2f}\n• Signal: {sig:+.2f}\n• Histogram: {macd-sig:+.2f}\n\nStatus: **{cross}**\n\n"
                        f"{'MACD crossed above signal = buy signal. Wait for confirmation above zero line.' if macd>sig else 'MACD below signal line = bearish pressure. Be cautious with new longs.'}")

        # SUPPORT / RESISTANCE
        elif any(w in q for w in ["support","resistance","مقاومة","دعم","level","مستوى"]):
            if use_ar:
                return (f"🎯 **مستويات الدعم والمقاومة**\n\n"
                        f"**مقاومات:**\n• المقاومة 1: ${bb_u:,.2f} (بولينجر العلوي)\n• المقاومة 2: ${hi52:,.0f} (أعلى 52 أسبوع)\n• MA200: ${ma200:,.0f}\n\n"
                        f"**دعومات:**\n• الدعم 1: ${bb_l:,.2f} (بولينجر السفلي)\n• الدعم 2: ${lo52:,.0f} (أدنى 52 أسبوع)\n• MA50: ${ma50:,.0f}\n\n"
                        f"**ATR (التقلب اليومي):** ${atr:,.2f}\n"
                        f"• وقف الخسارة المقترح: ${sl:,.2f} (1.5× ATR)\n"
                        f"• جني الأرباح 1: ${tp1:,.2f} | 2: ${tp2:,.2f}")
            else:
                return (f"🎯 **Support & Resistance Levels**\n\n"
                        f"**Resistances:**\n• R1: ${bb_u:,.2f} (Bollinger Upper)\n• R2: ${hi52:,.0f} (52W High)\n• MA200: ${ma200:,.0f}\n\n"
                        f"**Supports:**\n• S1: ${bb_l:,.2f} (Bollinger Lower)\n• S2: ${lo52:,.0f} (52W Low)\n• MA50: ${ma50:,.0f}\n\n"
                        f"**ATR (daily range):** ${atr:,.2f}\n"
                        f"• Suggested stop loss: ${sl:,.2f} (1.5× ATR)\n"
                        f"• Take profit 1: ${tp1:,.2f} | TP2: ${tp2:,.2f}")

        # VIX / FEAR
        elif any(w in q for w in ["vix","fear","خوف","تقلب","volatility"]):
            lvl = ("مرتفع — ذعر" if vix>30 else "مرتفع — قلق" if vix>22 else "منخفض — هدوء") if use_ar else \
                  ("High — panic" if vix>30 else "Elevated — fear" if vix>22 else "Low — calm")
            if use_ar:
                return (f"😨 **مؤشر الخوف VIX**\n\nالقيمة: **{vix:.1f}** | الحالة: **{lvl}**\n\n"
                        f"• VIX < 15: سوق هادئ — طلب منخفض على الذهب كملاذ آمن\n"
                        f"• VIX 15–25: قلق معتدل — بعض الطلب على الذهب\n"
                        f"• VIX > 25: خوف مرتفع — الذهب يتفوق عادةً\n"
                        f"• VIX > 40: ذعر تام — أداء الذهب التاريخي ممتاز\n\n"
                        f"الآن: {'الذهب في وضع قوي كملاذ آمن 🟢' if vix>22 else 'أسواق هادئة — الذهب أقل جاذبية كملاذ 🟡'}")
            else:
                return (f"😨 **VIX Fear Index**\n\nValue: **{vix:.1f}** | Level: **{lvl}**\n\n"
                        f"• VIX < 15: Calm — low safe-haven demand for gold\n"
                        f"• VIX 15–25: Moderate fear — some gold demand\n"
                        f"• VIX > 25: High fear — gold typically outperforms\n"
                        f"• VIX > 40: Panic — gold historically excels\n\n"
                        f"Currently: {'Gold well positioned as safe haven 🟢' if vix>22 else 'Calm markets — less urgency for gold 🟡'}")

        # DXY / DOLLAR
        elif any(w in q for w in ["dxy","dollar","دولار","usd","الدولار"]):
            if use_ar:
                return (f"💵 **مؤشر الدولار الأمريكي (DXY)**\n\nالقيمة: **{dxy:.2f}** | التغير: {dxy_ch:+.2f}%\n\n"
                        f"الذهب والدولار مرتبطان عكسياً بنسبة ~80%.\n\n"
                        f"• دولار ضعيف (DXY ينخفض) → الذهب يرتفع 🟢\n• دولار قوي (DXY يرتفع) → ضغط على الذهب 🔴\n\n"
                        f"اليوم: DXY {dxy_ch:+.2f}% → {'يدعم الذهب 🟢' if dxy_ch<-0.3 else 'يضغط على الذهب 🔴' if dxy_ch>0.3 else 'محايد 🟡'}\n\n"
                        f"مستويات رئيسية للدولار: دعم {dxy*0.97:.1f} | مقاومة {dxy*1.03:.1f}")
            else:
                return (f"💵 **US Dollar Index (DXY)**\n\nValue: **{dxy:.2f}** | Change: {dxy_ch:+.2f}%\n\n"
                        f"Gold and the dollar have ~80% inverse correlation.\n\n"
                        f"• Weak dollar (DXY falling) → Gold rises 🟢\n• Strong dollar (DXY rising) → Gold under pressure 🔴\n\n"
                        f"Today: DXY {dxy_ch:+.2f}% → {'Supports gold 🟢' if dxy_ch<-0.3 else 'Headwind for gold 🔴' if dxy_ch>0.3 else 'Neutral 🟡'}\n\n"
                        f"Key DXY levels: Support {dxy*0.97:.1f} | Resistance {dxy*1.03:.1f}")

        # INFLATION / CPI
        elif any(w in q for w in ["inflation","cpi","تضخم","أسعار المستهلك"]):
            if use_ar:
                return (f"🧾 **التضخم وعلاقته بالذهب**\n\n"
                        f"الذهب هو التحوط الكلاسيكي ضد التضخم منذ آلاف السنين.\n\n"
                        f"• تضخم مرتفع (CPI > 3%) → الذهب يرتفع تاريخياً\n"
                        f"• معدلات فائدة حقيقية سلبية → أفضل بيئة للذهب\n"
                        f"• المعدل الحقيقي = عائد 10Y - CPI\n\n"
                        f"السياق الحالي:\n"
                        f"• عائد 10Y: {us10y:.2f}%\n"
                        f"• إذا كان التضخم أعلى من {us10y:.1f}%، فالمعدل الحقيقي سلبي = صعودي للذهب 🟢")
            else:
                return (f"🧾 **Inflation & Gold**\n\n"
                        f"Gold is the classic inflation hedge — trusted for thousands of years.\n\n"
                        f"• High inflation (CPI > 3%) → Gold historically outperforms\n"
                        f"• Negative real rates → Best environment for gold\n"
                        f"• Real rate = 10Y yield - CPI\n\n"
                        f"Current context:\n"
                        f"• US 10Y yield: {us10y:.2f}%\n"
                        f"• If inflation > {us10y:.1f}%, real rate is negative = bullish for gold 🟢")

        # GOLD-SILVER RATIO
        elif any(w in q for w in ["silver","فضة","gold silver","ratio","نسبة"]):
            if use_ar:
                return (f"⚖️ **نسبة الذهب / الفضة (GSR)**\n\nالذهب: ${gold:,.2f} | الفضة: ${slv:,.2f}\nالنسبة الحالية: **{gsr:.1f}**\n\n"
                        f"• GSR < 60: الذهب رخيص نسبياً مقابل الفضة\n• GSR 60–80: نطاق عادي\n"
                        f"• GSR > 80: الذهب غالٍ نسبياً / الفضة رخيصة\n\n"
                        f"الآن {gsr:.1f}: {'الذهب رخيص نسبياً — ميزة للشراء 🟢' if gsr<65 else 'الذهب غالٍ نسبياً مقابل الفضة 🟡' if gsr>80 else 'في النطاق الطبيعي'}")
            else:
                return (f"⚖️ **Gold/Silver Ratio (GSR)**\n\nGold: ${gold:,.2f} | Silver: ${slv:,.2f}\nCurrent ratio: **{gsr:.1f}**\n\n"
                        f"• GSR < 60: Gold cheap vs silver\n• GSR 60–80: Normal range\n"
                        f"• GSR > 80: Gold expensive / silver cheap\n\n"
                        f"At {gsr:.1f}: {'Gold relatively cheap — buying advantage 🟢' if gsr<65 else 'Gold expensive vs silver 🟡' if gsr>80 else 'In normal range'}")

        # ISLAMIC / HALAL
        elif any(w in q for w in ["halal","حلال","islamic","إسلام","ربا","riba","شرع","sharia"]):
            if use_ar:
                return (f"☽ **الذهب في الإسلام والتمويل الإسلامي**\n\n"
                        f"✅ **مباح شرعاً:**\n• شراء وبيع الذهب المادي (مسكوك، سبائك) بالقبض الفوري\n"
                        f"• حسابات الذهب في البنوك الإسلامية (قبض فوري)\n• صناديق الذهب المدعومة بذهب مادي (ETF Shari'a-compliant)\n\n"
                        f"⚠️ **يحتاج إلى دراسة شرعية:**\n• العقود الآجلة للذهب (Futures) — قد تنطوي على ربا\n"
                        f"• عقود CFD — تداول بدون امتلاك فعلي، قد لا يكون حلالاً\n"
                        f"• الذهب الورقي (ETF غير مدعوم بذهب مادي)\n\n"
                        f"📌 **النصيحة:** استشر عالماً متخصصاً في فقه المعاملات المالية قبل تداول أي أداة مالية متعلقة بالذهب.")
            else:
                return (f"☽ **Gold in Islamic Finance**\n\n"
                        f"✅ **Generally permissible:**\n• Physical gold (coins, bars) with immediate delivery\n"
                        f"• Islamic bank gold savings accounts (immediate possession)\n• Shari'a-compliant gold ETFs backed by physical gold\n\n"
                        f"⚠️ **Requires scholarly review:**\n• Gold futures — may involve riba (interest)\n"
                        f"• CFDs — trading without ownership, may not be halal\n"
                        f"• Paper gold ETFs not backed by physical gold\n\n"
                        f"📌 Consult a qualified Islamic finance scholar before trading any gold derivative.")

        # SIGNAL / OVERALL
        elif any(w in q for w in ["signal","إشارة","overall","trend","اتجاه","تحليل","analysis","outlook","توقع"]):
            if use_ar:
                return (
                    f"📊 **التحليل الشامل للذهب الآن**\n\n"
                    f"الإشارة الكلية: **{overall[1]}** ({bull_pts} صاعد / {bear_pts} هابط)\n"
                    f"السعر: **${gold:,.2f}** ({ch_pct:+.2f}% اليوم)\n\n"
                    f"**المؤشرات الفنية:**\n"
                    f"• RSI {rsi:.1f} → {'ذروة بيع 🟢' if rsi<40 else 'ذروة شراء 🔴' if rsi>68 else 'محايد'}\n"
                    f"• MACD {'صاعد 🟢' if macd>sig else 'هابط 🔴'} ({macd:+.2f})\n"
                    f"• MA50 ${ma50:,.0f} — السعر {'فوقه 🟢' if gold>ma50 else 'تحته 🔴'}\n"
                    f"• MA200 ${ma200:,.0f} — السعر {'فوقه 🟢' if gold>ma200 else 'تحته 🔴'}\n\n"
                    f"**الاقتصاد الكلي:**\n"
                    f"• DXY {dxy:.1f} ({dxy_ch:+.2f}%) {'🟢' if dxy_ch<-0.3 else '🔴' if dxy_ch>0.3 else '🟡'}\n"
                    f"• VIX {vix:.1f} {'— خوف مرتفع 🟢' if vix>22 else '— هدوء 🟡'}\n"
                    f"• S&P500 {spx_ch:+.2f}% {'— هبوط يدعم الذهب 🟢' if spx_ch<-1 else '— صعود يقلل الطلب 🔴' if spx_ch>1 else '🟡'}\n\n"
                    f"**مستويات رئيسية:**\n"
                    f"• دعم: ${bb_l:,.0f} | ${ma50:,.0f}\n"
                    f"• مقاومة: ${bb_u:,.0f} | ${hi52:,.0f}\n"
                    f"• وقف الخسارة: ${sl:,.0f} | TP1: ${tp1:,.0f} | TP2: ${tp2:,.0f}\n\n"
                    f"⚠️ تحليل تعليمي فقط."
                )
            else:
                return (
                    f"📊 **Comprehensive Gold Analysis**\n\n"
                    f"Overall signal: **{overall[0]}** ({bull_pts} bullish / {bear_pts} bearish)\n"
                    f"Price: **${gold:,.2f}** ({ch_pct:+.2f}% today)\n\n"
                    f"**Technical Indicators:**\n"
                    f"• RSI {rsi:.1f} → {'Oversold 🟢' if rsi<40 else 'Overbought 🔴' if rsi>68 else 'Neutral'}\n"
                    f"• MACD {'bullish 🟢' if macd>sig else 'bearish 🔴'} ({macd:+.2f})\n"
                    f"• MA50 ${ma50:,.0f} — price {'above 🟢' if gold>ma50 else 'below 🔴'}\n"
                    f"• MA200 ${ma200:,.0f} — price {'above 🟢' if gold>ma200 else 'below 🔴'}\n\n"
                    f"**Macro:**\n"
                    f"• DXY {dxy:.1f} ({dxy_ch:+.2f}%) {'🟢' if dxy_ch<-0.3 else '🔴' if dxy_ch>0.3 else '🟡'}\n"
                    f"• VIX {vix:.1f} {'— elevated fear 🟢' if vix>22 else '— calm 🟡'}\n"
                    f"• S&P500 {spx_ch:+.2f}% {'— falling, gold demand up 🟢' if spx_ch<-1 else '— rising, less gold demand 🔴' if spx_ch>1 else '🟡'}\n\n"
                    f"**Key levels:**\n"
                    f"• Support: ${bb_l:,.0f} | ${ma50:,.0f}\n"
                    f"• Resistance: ${bb_u:,.0f} | ${hi52:,.0f}\n"
                    f"• Stop loss: ${sl:,.0f} | TP1: ${tp1:,.0f} | TP2: ${tp2:,.0f}\n\n"
                    f"⚠️ Educational analysis only."
                )

        # DEFAULT — general gold info
        else:
            topics_ar = ("**يمكنني الإجابة عن:**\n• سعر الذهب الآن\n• هل أشتري أم أبيع؟\n"
                         "• مستويات الدعم والمقاومة\n• مؤشر RSI / MACD / VIX / DXY\n"
                         "• نسبة الذهب/الفضة\n• التضخم والذهب\n• الذهب والإسلام (حلال؟)\n"
                         "• التحليل الشامل للسوق")
            topics_en = ("**I can answer about:**\n• Current gold price\n• Should I buy or sell?\n"
                         "• Support & resistance levels\n• RSI / MACD / VIX / DXY\n"
                         "• Gold/Silver ratio\n• Inflation & gold\n• Islamic finance & gold\n"
                         "• Full market analysis")
            if use_ar:
                return (f"☽ مرحباً! أنا **مستشار مانسا** للذهب — يعمل بالكامل بدون اتصال بأي خدمة خارجية.\n\n"
                        f"السعر الحالي: **${gold:,.2f}** | الإشارة: **{overall[1]}**\n\n{topics_ar}")
            else:
                return (f"☽ Hello! I'm **MANSA Gold Advisor** — works completely offline, no external API needed.\n\n"
                        f"Current price: **${gold:,.2f}** | Signal: **{overall[0]}**\n\n{topics_en}")

    # ── Build TA data ─────────────────────────────────────────────────────────
    ta_data = get_ta_advisor()

    # ── Welcome message ───────────────────────────────────────────────────────
    if not st.session_state["chat_init_done"]:
        overall_sig = advisor_answer("signal analysis", ta_data)
        welcome = (
            f"☽ **أهلاً بك في مستشار مانسا للذهب**\n\n"
            f"أنا مستشار ذكي يعمل بالكامل بدون مفتاح API أو رسوم — أجيب بناءً على بيانات السوق الحية.\n\n"
            f"💡 اسأل مثلاً: *هل أشتري الذهب الآن؟* أو *ما مستويات الدعم؟*"
        ) if use_ar else (
            f"☽ **Welcome to MANSA Gold Advisor**\n\n"
            f"I'm a smart advisor that works completely free — no API key, no charges — answering based on live market data.\n\n"
            f"💡 Try asking: *Should I buy gold now?* or *What are the support levels?*"
        )
        st.session_state["chat_history"] = [{"role":"assistant","content":welcome}]
        st.session_state["chat_init_done"] = True

    # ── Quick action buttons ───────────────────────────────────────────────────
    st.markdown(f"<div class='section-label'>⚡ {'أسئلة سريعة' if use_ar else 'Quick Questions'}</div>", unsafe_allow_html=True)
    quick_q = (["هل أشتري الآن؟","ما سعر الذهب؟","مستويات الدعم والمقاومة","تحليل RSI","الذهب والإسلام","تحليل شامل"]
               if use_ar else
               ["Should I buy now?","Current gold price","Support & resistance","RSI analysis","Gold & Islamic finance","Full market analysis"])
    q_cols = st.columns(3)
    triggered_q = None
    for i, qq in enumerate(quick_q):
        with q_cols[i % 3]:
            if st.button(qq, key=f"qq_{i}", use_container_width=True):
                triggered_q = qq
    st.markdown("<br>", unsafe_allow_html=True)

    # ── Chat history — scrollable bubble UI ─────────────────────────────────
    msgs_html = ""
    for msg in st.session_state["chat_history"]:
        is_user  = msg["role"] == "user"
        align    = "flex-end" if is_user else "flex-start"
        bg_style = "rgba(122,90,4,0.25)" if is_user else C["card2"]
        bdr      = C["gold"]+"99" if is_user else C["border2"]
        avatar   = "\U0001f464" if is_user else "\u262d"
        radius   = "14px 14px 4px 14px" if is_user else "14px 14px 14px 4px"
        rtl_s    = "direction:rtl;text-align:right;" if use_ar and not is_user else ""
        who_lbl  = ("\u0623\u0646\u062a" if use_ar else "YOU") if is_user else "MANSA \u262d"
        who_col  = C["muted"] if is_user else C["gold"]
        content  = msg["content"].replace("\n","<br>").replace("**","<b>",100)
        msgs_html += f"""
        <div style='display:flex;justify-content:{align};margin-bottom:14px;'>
          <div style='max-width:83%;background:{bg_style};border:1px solid {bdr};
                      border-radius:{radius};padding:12px 16px;'>
            <div style='font-size:10px;letter-spacing:.12em;color:{who_col};
                        font-weight:700;margin-bottom:6px;'>
              {avatar} &nbsp; {who_lbl}
            </div>
            <div style='font-family:Cairo,serif;font-size:{"15px" if use_ar else "14px"};
                        color:{C["text"]};line-height:1.8;{rtl_s}'>
              {content}
            </div>
          </div>
        </div>"""
    st.markdown(
        f"<div style='max-height:500px;overflow-y:auto;padding:12px;"
        f"border:1px solid {C['border2']};border-radius:10px;"
        f"background:{C['bg']};margin-bottom:12px;' id='cmsg'>"
        f"{msgs_html}</div>"
        f"<script>var e=document.getElementById('cmsg');if(e)e.scrollTop=e.scrollHeight;</script>",
        unsafe_allow_html=True
    )

    # ── Input row ─────────────────────────────────────────────────────────────
    inp_c, clr_c = st.columns([9, 1])
    with inp_c:
        user_input = st.text_input(
            "", placeholder=L.get("chatbot_placeholder","اكتب سؤالك هنا... اضغط Enter للإرسال"),
            key="chat_input", label_visibility="collapsed"
        )
        send = st.button(
            ("▶ " + L.get("chatbot_send","إرسال")),
            key="chat_send_btn", type="primary", use_container_width=True
        )
    with clr_c:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🗑️", key="chat_clear_btn",
                     help="مسح المحادثة" if use_ar else "Clear chat"):
            st.session_state["chat_history"]  = []
            st.session_state["chat_init_done"]= False
            st.rerun()

    # ── Process message ───────────────────────────────────────────────────────
    msg_to_send = triggered_q or (user_input.strip() if send and user_input else None)
    if msg_to_send:
        st.session_state["chat_history"].append({"role":"user","content":msg_to_send})

        api_key = get_api_key()

        if api_key:
            # ── Claude API path — unlimited questions ─────────────────────────
            with st.spinner("☽ " + ("جاري التفكير..." if use_ar else "Thinking...")):
                try:
                    import urllib.request as _ur2, json as _j2

                    # Build system prompt with live market context
                    lang_name = {"العربية 🇸🇦":"Arabic","English 🇬🇧":"English",
                                 "Français 🇫🇷":"French","Türkçe 🇹🇷":"Turkish",
                                 "اردو 🇵🇰":"Urdu"}.get(st.session_state["lang"],"English")
                    ma50_  = ta_data.get("ma50")  or 0
                    ma200_ = ta_data.get("ma200") or 0
                    rsi_   = ta_data.get("rsi")   or 50
                    macd_  = ta_data.get("macd")  or 0
                    sig_   = ta_data.get("sig")   or 0
                    bb_u_  = ta_data.get("bb_u")  or 0
                    bb_l_  = ta_data.get("bb_l")  or 0
                    atr_   = ta_data.get("atr")   or 0

                    system_p = f"""You are MANSA, an expert AI gold trading advisor.
Always respond in {lang_name}. Match the user's language exactly.

LIVE MARKET DATA RIGHT NOW:
- Gold Spot: ${g_ref:,.2f} USD/oz (24K) | Change: {live['gold']['pct']:+.2f}% today
- Silver: ${live['silver']['price']:,.2f} | Oil: ${live['oil']['price']:,.2f} | DXY: {live['dxy']['price']:,.2f}
- VIX: {live['vix']['price']:,.1f} | US10Y: {live['us10y']['price']:,.2f}% | S&P500 change: {live['spx']['pct']:+.2f}%

TECHNICAL ANALYSIS:
- MA50: ${ma50_:,.0f} | MA200: ${ma200_:,.0f} | Price vs MA50: {'ABOVE ✅' if g_ref>ma50_ else 'BELOW ⚠️'}
- RSI(14): {rsi_:.1f} | {'OVERSOLD 🟢' if rsi_<35 else 'OVERBOUGHT 🔴' if rsi_>70 else 'NEUTRAL'}
- MACD: {macd_:+.2f} vs Signal {sig_:+.2f} | {'BULLISH 🟢' if macd_>sig_ else 'BEARISH 🔴'}
- Bollinger: Upper ${bb_u_:,.0f} | Lower ${bb_l_:,.0f}
- ATR(14): ${atr_:,.2f} | Stop loss suggestion: ${g_ref-1.5*atr_:,.0f} | TP1: ${g_ref+1.5*atr_:,.0f}

PRIMARY MARKET: {st.session_state['primary_mkt']}

Rules:
- Give specific, actionable advice with exact price levels
- Always mention actual numbers from the live data above
- For Islamic finance questions, be scholarly and careful
- End with a one-line disclaimer that this is educational only
- Be concise: 3-5 paragraphs max"""

                    # Only send last 10 exchanges to keep tokens manageable
                    hist_for_api = st.session_state["chat_history"][-20:]  # last 10 exchanges
                    api_msgs = [{"role":m["role"],"content":m["content"]}
                                for m in hist_for_api
                                if m["role"] in ("user","assistant")]

                    payload = _j2.dumps({
                        "model":      "claude-sonnet-4-20250514",
                        "max_tokens": 800,
                        "system":     system_p,
                        "messages":   api_msgs,
                    }).encode()

                    req2 = _ur2.Request(
                        "https://api.anthropic.com/v1/messages",
                        data=payload,
                        headers={
                            "Content-Type":      "application/json",
                            "x-api-key":         api_key,
                            "anthropic-version": "2023-06-01",
                        },
                        method="POST"
                    )
                    with _ur2.urlopen(req2, timeout=25) as resp2:
                        d2 = _j2.loads(resp2.read().decode())
                    reply = "".join(b["text"] for b in d2.get("content",[])
                                    if b.get("type")=="text")
                    if not reply:
                        raise ValueError("empty response")

                except Exception as ex:
                    err_str = str(ex)
                    # Friendly error messages
                    if "401" in err_str:
                        err_msg = ("⚠️ مفتاح API غير صحيح. تحقق من مفتاحك في console.anthropic.com"
                                   if use_ar else
                                   "⚠️ Invalid API key. Check your key at console.anthropic.com")
                    elif "429" in err_str:
                        err_msg = ("⚠️ تجاوزت حد الاستخدام. انتظر قليلاً وأعد المحاولة."
                                   if use_ar else
                                   "⚠️ Rate limit reached. Please wait a moment and try again.")
                    elif "timeout" in err_str.lower() or "timed out" in err_str.lower():
                        err_msg = ("⚠️ انتهت مهلة الاتصال. سأستخدم التحليل المحلي بدلاً من ذلك:"
                                   if use_ar else
                                   "⚠️ Connection timeout. Using local analysis instead:")
                        err_msg += "\n\n" + advisor_answer(msg_to_send, ta_data)
                    else:
                        err_msg = ("⚠️ خطأ: " if use_ar else "⚠️ Error: ") + err_str[:120]
                        err_msg += "\n\n" + advisor_answer(msg_to_send, ta_data)
                    reply = err_msg

        else:
            # ── Offline rule engine — no API key ─────────────────────────────
            reply = advisor_answer(msg_to_send, ta_data)

        st.session_state["chat_history"].append({"role":"assistant","content":reply})
        st.rerun()

    # ── Disclaimer ────────────────────────────────────────────────────────────
    api_key_set = bool(get_api_key())
    st.markdown(f"""
    <div style='background:{C['card']};border:1px solid {C['border']};border-radius:4px;
                padding:8px 16px;display:flex;justify-content:space-between;align-items:center;margin-top:1rem;'>
      <div style='font-size:11px;font-style:italic;color:{C['dim']};'>
        ⚠️ {L['disclaimer']}
      </div>
      <div style='font-size:10px;color:{"#52B788" if api_key_set else C['muted']};'>
        {"🟢 Claude API · أسئلة غير محدودة" if api_key_set and use_ar else
         "🟢 Claude API · Unlimited questions" if api_key_set else
         "🟡 وضع محلي · بدون مفتاح API" if use_ar else
         "🟡 Offline mode · No API key set"}
      </div>
    </div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: ABOUT MANSA
# ═══════════════════════════════════════════════════════════════════════════════
elif nav == L["nav_about"]:
    use_ar_a = st.session_state["lang"].startswith("ال") or st.session_state["lang"].startswith("اردو")
    ph("🏛️  " + L.get("nav_about","About Mansa").replace("🏛️  ",""))

    # ── Logo showcase ─────────────────────────────────────────────────────────
    st.markdown(f"<div class='section-label'>{'الشعارات · واحدة لكل تصميم' if use_ar_a else 'Brand Logos · One per Design Theme'}</div>", unsafe_allow_html=True)
    logo_cols = st.columns(3)
    for col, theme_key in zip(logo_cols, list(THEMES.keys())):
        svg = get_logo_svg(theme_key, width=200)
        t   = THEMES[theme_key]
        with col:
            st.markdown(f"""
            <div style='background:{t['card2']};border:1px solid {t['gold']}55;border-radius:8px;
                        padding:20px;text-align:center;'>
              {svg}
              <div style='font-family:{t['font_h']},serif;font-size:11px;color:{t['gold']};
                          margin-top:10px;letter-spacing:.15em;'>{theme_key}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Mansa Musa story ──────────────────────────────────────────────────────
    st.markdown(f"<div class='section-label'>{'لماذا مانسا؟ · قصة مانسا موسى' if use_ar_a else 'Why Mansa? · The Story of Mansa Musa'}</div>", unsafe_allow_html=True)

    mc1, mc2 = st.columns([2,1], gap="large")
    with mc1:
        st.markdown(f"""
        <div style='background:{C['card2']};border:1px solid {C['border2']};border-radius:8px;padding:28px 32px;'>
          <div style='font-family:{C['font_h']},"Cairo",serif;font-size:28px;font-weight:900;
                      color:{C['gold_hi']};margin-bottom:14px;'>
            ☽ &nbsp; {'مانسا موسى — أغنى رجل في التاريخ' if use_ar_a else 'Mansa Musa — The Richest Man in History'}
          </div>
          <div style='font-family:{C['font_b']},"Cairo",sans-serif;font-size:{"15px" if use_ar_a else "14px"};
                      color:{C['text']};line-height:1.9;{"direction:rtl;text-align:right;" if use_ar_a else ""}'>
            {'مانسا موسى (1280–1337م) هو الإمبراطور العاشر لإمبراطورية مالي الإسلامية في غرب أفريقيا، ويُعدّ أثرى إنسان عرفه التاريخ على الإطلاق. استمدّ ثروته الهائلة من احتياطيات الذهب والملح التي كانت تتحكم إمبراطوريته في جُلّ تجارتها. في عام 1324م، قاد حجّه الأسطوري إلى مكة المكرمة في موكب بلغ أكثر من 60,000 شخص يحملون قوافل من الذهب، فأدّى توزيعه السخيّ للذهب على طول الطريق إلى انهيار أسعاره في مصر والشرق الأوسط لسنوات. سُمِّيت هذه المنصة "مانسا" تيمّنًا به، إذ تجمع بين إرث الذهب الإسلامي العريق والذكاء المالي الحديث.' if use_ar_a else 'Mansa Musa (1280–1337 CE) was the tenth emperor of the Mali Empire in West Africa and is widely regarded as the wealthiest individual in all of recorded history. His extraordinary fortune came from his empire\'s vast reserves of gold and salt, which dominated West African trade routes. In 1324 CE, he embarked on a legendary pilgrimage to Mecca with a caravan of over 60,000 people and enormous quantities of gold. His generous distribution of gold along the route caused gold prices to collapse across Egypt and the Middle East for over a decade. This platform is named MANSA in his honour — uniting the ancient Islamic gold legacy with modern financial intelligence.'}
          </div>
          <div style='margin-top:16px;padding:12px 16px;background:{C['card']};border-left:3px solid {C['gold']};border-radius:3px;'>
            <div style='font-family:{C['font_b']},"Cairo",sans-serif;font-size:12px;font-style:italic;color:{C['muted']};{"direction:rtl;text-align:right;" if use_ar_a else ""}'>
              {'ثروته المُقدَّرة بأكثر من 400 مليار دولار بالقيم الحديثة تجعل منه ثروةً تتجاوز ثروة أثرى أثرياء اليوم.' if use_ar_a else 'His estimated wealth of over $400 billion in modern values makes him richer than any individual alive today.'}
            </div>
          </div>
        </div>""", unsafe_allow_html=True)

    with mc2:
        # Decorative stats
        mansa_stats = [
            ("👑", "1280–1337", "CE / م"),
            ("🌍", "Mali Empire", "غرب أفريقيا"),
            ("🥇", "$400B+", "Estimated wealth"),
            ("🕌", "60,000+", "Hajj caravan"),
            ("📉", "10 years", "Gold price impact"),
        ]
        for icon, val, lbl in mansa_stats:
            st.markdown(f"""
            <div class='stat-card' style='text-align:center;margin-bottom:8px;'>
              <div style='font-size:22px;'>{icon}</div>
              <div class='stat-value' style='font-size:16px;margin-top:4px;'>{val}</div>
              <div style='font-size:10px;color:{C['dim']};'>{lbl}</div>
            </div>""", unsafe_allow_html=True)

    # ── Platform info ─────────────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(f"<div class='section-label'>{'عن المنصة' if use_ar_a else 'About the Platform'}</div>", unsafe_allow_html=True)

    feat_list = [
        ("🏠", "Dashboard / لوحة التحكم", "Live gold prices, primary market, purities, stocks and key statistics" if not use_ar_a else "أسعار الذهب المباشرة، السوق الرئيسي، العيارات، الأسهم والإحصائيات"),
        ("🌍", "Markets / الأسواق", "16 Arab & global gold markets with live FX conversion" if not use_ar_a else "16 سوقًا عربيًا وعالميًا مع تحويل العملات الحي"),
        ("🤖", "AI Predictions / التوقعات", "6 ML algorithms predicting next-day gold price" if not use_ar_a else "6 خوارزميات ذكاء اصطناعي لتوقع سعر الذهب في اليوم التالي"),
        ("💬", "AI Chatbot / المستشار الذكي", "Claude-powered gold advisor with live market context" if not use_ar_a else "مستشار ذهب مدعوم بـ Claude مع بيانات السوق الحية"),
        ("🎮", "Mansa Game / لعبة مانسا", "Collect gold coins, unlock AI quiz questions" if not use_ar_a else "اجمع قطع الذهب وافتح أسئلة الذكاء الاصطناعي"),
        ("📈", "Charts / الرسوم البيانية", "Candlestick, MA, correlation heatmap" if not use_ar_a else "شموع يابانية، متوسطات متحركة، خريطة الترابط"),
        ("🔭", "Simulator / المحاكي", "Macro scenario simulation with tornado chart" if not use_ar_a else "محاكاة السيناريوهات الكلية مع رسم الإعصار"),
        ("⚙️", "Settings / الإعدادات", "Themes, languages, markets, feature deep-dives" if not use_ar_a else "السمات، اللغات، الأسواق، تعمق في المؤشرات"),
    ]
    fc2 = st.columns(4)
    for i, (icon, name, desc) in enumerate(feat_list):
        with fc2[i % 4]:
            st.markdown(f"""
            <div class='stat-card' style='margin-bottom:8px;'>
              <div style='font-size:20px;margin-bottom:6px;'>{icon}</div>
              <div style='font-family:{C['font_h']},serif;font-size:10px;font-weight:700;
                          color:{C['gold']};margin-bottom:4px;'>{name}</div>
              <div style='font-size:11px;color:{C['muted']};'>{desc}</div>
            </div>""", unsafe_allow_html=True)
        if i % 4 == 3:
            st.markdown("<br>", unsafe_allow_html=True)
            fc2 = st.columns(4)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: MANSA GAME 🎮
# ═══════════════════════════════════════════════════════════════════════════════
elif nav == L["nav_game"]:
    use_ar_g = st.session_state["lang"].startswith("ال") or st.session_state["lang"].startswith("اردو")
    ph("🎮  " + L.get("nav_game","Mansa Game").replace("🎮  ",""),
       "اجمع 10 قطع ذهب لفتح 3 أسئلة مع مستشار الذكاء الاصطناعي" if use_ar_g else "Collect 10 gold coins to unlock 3 AI quiz questions")

    # Score tracking
    if "game_score" not in st.session_state:
        st.session_state["game_score"] = 0
    if "game_questions_unlocked" not in st.session_state:
        st.session_state["game_questions_unlocked"] = 0
    if "game_quiz_answers" not in st.session_state:
        st.session_state["game_quiz_answers"] = {}

    # Score display
    sc1, sc2, sc3 = st.columns(3)
    with sc1:
        st.markdown(f"""<div class='stat-card' style='text-align:center;'>
          <div class='stat-label'>{'النقاط' if use_ar_g else 'Score'}</div>
          <div class='stat-value' style='font-size:28px;color:{C['gold_hi']};'>
            {st.session_state['game_score']} 🪙
          </div></div>""", unsafe_allow_html=True)
    with sc2:
        q_unlocked = st.session_state["game_score"] // 10
        st.markdown(f"""<div class='stat-card' style='text-align:center;'>
          <div class='stat-label'>{'الأسئلة المفتوحة' if use_ar_g else 'Questions Unlocked'}</div>
          <div class='stat-value' style='font-size:28px;color:{C['green']};'>
            {q_unlocked * 3} 🎓
          </div></div>""", unsafe_allow_html=True)
    with sc3:
        next_at = 10 - (st.session_state["game_score"] % 10)
        st.markdown(f"""<div class='stat-card' style='text-align:center;'>
          <div class='stat-label'>{'حتى السؤال التالي' if use_ar_g else 'Coins Until Next Quiz'}</div>
          <div class='stat-value' style='font-size:28px;color:{C['accent']};'>
            {next_at} 🥇
          </div></div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Game canvas ───────────────────────────────────────────────────────────
    theme_colors = {
        "bg":       C["bg"],
        "gold":     C["gold"],
        "gold_hi":  C["gold_hi"],
        "text":     C["text"],
        "green":    C["green"],
        "red":      C["red"],
        "card":     C["card"],
        "muted":    C["muted"],
    }

    game_html = f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<style>
  body {{ margin:0; background:{theme_colors['bg']}; display:flex; flex-direction:column;
          align-items:center; font-family:'Cairo',sans-serif; overflow:hidden; }}
  canvas {{ border:2px solid {theme_colors['gold']}55; border-radius:8px;
            box-shadow: 0 0 20px {theme_colors['gold']}33; }}
  #ui {{ color:{theme_colors['gold']}; font-size:14px; margin:8px 0 4px;
         letter-spacing:.1em; display:flex; gap:24px; align-items:center; }}
  #msg {{ color:{theme_colors['gold_hi']}; font-size:13px; min-height:20px; margin:4px 0; font-style:italic; }}
  button {{ background:linear-gradient(135deg,{theme_colors['card']},{theme_colors['gold']}66);
            color:{theme_colors['gold_hi']}; border:1px solid {theme_colors['gold']}88;
            padding:8px 22px; border-radius:4px; cursor:pointer; font-size:13px;
            font-family:'Cairo',sans-serif; letter-spacing:.1em; }}
  button:hover {{ opacity:.85; }}
</style>
</head>
<body>
<div id="ui">
  <span>🪙 Score: <b id="score">0</b></span>
  <span>❤️ Lives: <b id="lives">3</b></span>
  <span>📏 Speed: <b id="speed">1x</b></span>
</div>
<div id="msg">Press SPACE or tap to start ☽ مانسا</div>
<canvas id="c" width="800" height="260"></canvas>
<br>
<button id="startBtn" onclick="startGame()">▶ {'ابدأ اللعبة' if use_ar_g else 'Start Game'}</button>

<script>
const canvas = document.getElementById('c');
const ctx    = canvas.getContext('2d');
const W = canvas.width, H = canvas.height;

// ── Game state ────────────────────────────────────────────────────────────
let state = 'idle'; // idle | running | dead
let score = 0, lives = 3, frame = 0, gameSpeed = 4;
let animId = null;

// ── Ground ────────────────────────────────────────────────────────────────
const GROUND = H - 50;

// ── Mansa character ───────────────────────────────────────────────────────
const mansa = {{
  x: 80, y: GROUND, w: 38, h: 58,
  vy: 0, jumping: false, legPhase: 0,
  jump() {{
    if (!this.jumping) {{
      this.vy = -16;
      this.jumping = true;
    }}
  }},
  update() {{
    this.vy += 0.8;
    this.y += this.vy;
    if (this.y >= GROUND) {{
      this.y = GROUND; this.vy = 0; this.jumping = false;
    }}
    if (!this.jumping) this.legPhase += 0.25;
  }},
  draw() {{
    const x = this.x, y = this.y - this.h;
    // Robe (white/ivory)
    ctx.fillStyle = '#F5F0E8';
    ctx.beginPath();
    ctx.moveTo(x+4, y+18);
    ctx.lineTo(x-4, y+this.h);
    ctx.lineTo(x+this.w+4, y+this.h);
    ctx.lineTo(x+this.w-4, y+18);
    ctx.closePath();
    ctx.fill();
    // Robe shadow detail
    ctx.strokeStyle = '#C8BFA0'; ctx.lineWidth=1;
    ctx.stroke();
    // Legs peeking out
    const legSwing = Math.sin(this.legPhase)*6;
    ctx.fillStyle='#3A2010';
    // Left leg
    ctx.fillRect(x+8, y+this.h-14, 7, 14+legSwing);
    // Right leg
    ctx.fillRect(x+this.w-15, y+this.h-14, 7, 14-legSwing);
    // Head (dark skin)
    ctx.fillStyle='#5C3317';
    ctx.beginPath();
    ctx.arc(x+this.w/2, y+10, 12, 0, Math.PI*2);
    ctx.fill();
    // Face highlight
    ctx.fillStyle='#7A4525';
    ctx.beginPath();
    ctx.arc(x+this.w/2-2, y+8, 6, 0, Math.PI*2);
    ctx.fill();
    // Eyes
    ctx.fillStyle='white';
    ctx.fillRect(x+this.w/2-6, y+6, 4, 4);
    ctx.fillRect(x+this.w/2+2, y+6, 4, 4);
    ctx.fillStyle='#1A0800';
    ctx.fillRect(x+this.w/2-5, y+7, 2, 2);
    ctx.fillRect(x+this.w/2+3, y+7, 2, 2);
    // Turban (gold + purple)
    ctx.fillStyle='{theme_colors['gold']}';
    ctx.beginPath();
    ctx.ellipse(x+this.w/2, y+2, 14, 8, 0, Math.PI, 2*Math.PI);
    ctx.fill();
    ctx.fillStyle='#7B2FBE';
    ctx.beginPath();
    ctx.arc(x+this.w/2, y-1, 10, Math.PI, 2*Math.PI);
    ctx.fill();
    // Crescent on turban
    ctx.fillStyle='{theme_colors['gold_hi']}';
    ctx.font='10px serif';
    ctx.fillText('☽', x+this.w/2-5, y+1);
  }}
}};

// ── Obstacles (rocks / dark stones) ──────────────────────────────────────
let obstacles = [];
function spawnObstacle() {{
  const h = 25 + Math.random()*25;
  obstacles.push({{ x: W+20, y: GROUND-h+5, w:22, h }});
}}

// ── Gold coins ────────────────────────────────────────────────────────────
let coins = [];
function spawnCoin() {{
  const yPos = GROUND - 30 - Math.random()*80;
  coins.push({{ x: W+20, y: yPos, r: 10, collected: false, flash: 0 }});
}}

// ── Particles ─────────────────────────────────────────────────────────────
let particles = [];
function burst(x, y) {{
  for(let i=0;i<10;i++) {{
    particles.push({{
      x, y,
      vx: (Math.random()-0.5)*6,
      vy: (Math.random()-0.7)*6,
      life: 30,
      color: Math.random()>0.5 ? '{theme_colors['gold_hi']}' : '{theme_colors['gold']}'
    }});
  }}
}}

// ── Background decorations ────────────────────────────────────────────────
const stars = Array.from({{length:40}}, ()=>
  ({{ x:Math.random()*W, y:Math.random()*(GROUND-60), r:Math.random()*1.5, speed:Math.random()*0.3+0.1 }}));

function drawBackground() {{
  // Sky gradient
  const grad = ctx.createLinearGradient(0,0,0,GROUND);
  grad.addColorStop(0, '{theme_colors['bg']}');
  grad.addColorStop(1, '#0D0820');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, W, H);
  // Scrolling stars
  ctx.fillStyle = '#F5C84266';
  stars.forEach(s => {{
    s.x -= s.speed * gameSpeed * 0.3;
    if (s.x < 0) s.x = W;
    ctx.beginPath();
    ctx.arc(s.x, s.y, s.r, 0, Math.PI*2);
    ctx.fill();
  }});
  // Ground line
  ctx.fillStyle = '{theme_colors['gold']}33';
  ctx.fillRect(0, GROUND+5, W, 3);
  ctx.fillStyle = '#1A0F05';
  ctx.fillRect(0, GROUND+8, W, H-GROUND-8);
  // Ground texture dots
  ctx.fillStyle = '{theme_colors['gold']}22';
  for(let gx=frame%40;gx<W;gx+=40)
    ctx.fillRect(gx, GROUND+6, 20, 2);
}}

function drawObstacles() {{
  obstacles.forEach(o => {{
    // Stone shape
    ctx.fillStyle='#3A3020';
    ctx.beginPath();
    ctx.roundRect(o.x, o.y, o.w, o.h, 4);
    ctx.fill();
    ctx.strokeStyle='{theme_colors['gold']}44'; ctx.lineWidth=1;
    ctx.stroke();
    // Glint
    ctx.fillStyle='#6A5830';
    ctx.fillRect(o.x+4, o.y+4, o.w-8, 4);
  }});
}}

function drawCoins() {{
  coins.forEach(coin => {{
    if(coin.collected) return;
    const pulse = Math.sin(frame*0.1)*2;
    // Outer glow
    ctx.shadowBlur=12; ctx.shadowColor='{theme_colors['gold']}';
    ctx.fillStyle='{theme_colors['gold_hi']}';
    ctx.beginPath();
    ctx.arc(coin.x, coin.y, coin.r+pulse*0.3, 0, Math.PI*2);
    ctx.fill();
    ctx.shadowBlur=0;
    // Inner
    ctx.fillStyle='{theme_colors['gold']}';
    ctx.beginPath();
    ctx.arc(coin.x, coin.y, coin.r-2+pulse*0.2, 0, Math.PI*2);
    ctx.fill();
    // Symbol
    ctx.fillStyle='#3A2800';
    ctx.font='bold 9px serif';
    ctx.textAlign='center'; ctx.textBaseline='middle';
    ctx.fillText('$', coin.x, coin.y);
    ctx.textAlign='left'; ctx.textBaseline='alphabetic';
  }});
}}

function drawParticles() {{
  particles.forEach(p => {{
    ctx.globalAlpha = p.life/30;
    ctx.fillStyle = p.color;
    ctx.beginPath();
    ctx.arc(p.x, p.y, 3, 0, Math.PI*2);
    ctx.fill();
    p.x+=p.vx; p.y+=p.vy; p.vy+=0.2; p.life--;
  }});
  ctx.globalAlpha=1;
  particles = particles.filter(p=>p.life>0);
}}

// ── Collision ─────────────────────────────────────────────────────────────
function rectsOverlap(ax,ay,aw,ah, bx,by,bw,bh) {{
  return ax<bx+bw && ax+aw>bx && ay<by+bh && ay+ah>by;
}}

// ── Communicate score to Streamlit ────────────────────────────────────────
function reportScore(s) {{
  try {{
    window.parent.postMessage({{type:'mansa_score', score:s}}, '*');
  }} catch(e){{}}
}}

// ── Main loop ─────────────────────────────────────────────────────────────
let obstacleTick=0, coinTick=0, lastScore=0;
function loop() {{
  frame++;
  gameSpeed = 4 + Math.floor(score/20)*0.5;
  document.getElementById('speed').textContent = (gameSpeed/4).toFixed(1)+'x';

  // Spawn
  obstacleTick++;
  if(obstacleTick > Math.max(60, 110-score)) {{
    obstacleTick=0;
    if(Math.random()<0.7) spawnObstacle();
  }}
  coinTick++;
  if(coinTick > 45) {{
    coinTick=0;
    if(Math.random()<0.6) spawnCoin();
  }}

  // Move
  obstacles.forEach(o=>{{ o.x -= gameSpeed; }});
  coins.forEach(c=>{{ c.x -= gameSpeed*0.9; }});
  obstacles = obstacles.filter(o=>o.x>-50);
  coins     = coins.filter(c=>c.x>-30);
  mansa.update();

  // Coin collection
  coins.forEach(coin=>{{
    if(!coin.collected &&
       rectsOverlap(mansa.x, mansa.y-mansa.h, mansa.w, mansa.h,
                   coin.x-coin.r, coin.y-coin.r, coin.r*2, coin.r*2)) {{
      coin.collected=true;
      score++;
      burst(coin.x, coin.y);
      document.getElementById('score').textContent=score;
      reportScore(score);
      // Milestone message
      if(score%10===0) {{
        document.getElementById('msg').textContent =
          '🎓 {'تهانينا! فتحت 3 أسئلة' if use_ar_g else 'Unlocked 3 quiz questions!'} · Score: '+score;
      }} else {{
        document.getElementById('msg').textContent = '🪙 +1 · Total: '+score;
      }}
    }}
  }});

  // Obstacle collision
  const mx=mansa.x+4, my=mansa.y-mansa.h+8, mw=mansa.w-8, mh=mansa.h-8;
  for(let o of obstacles) {{
    if(rectsOverlap(mx,my,mw,mh, o.x+3,o.y,o.w-6,o.h)) {{
      lives--;
      document.getElementById('lives').textContent=lives;
      obstacles = obstacles.filter(ob=>ob!==o);
      burst(mansa.x+mansa.w/2, mansa.y-mansa.h/2);
      if(lives<=0) {{ die(); return; }}
      break;
    }}
  }}

  // Draw
  drawBackground();
  drawObstacles();
  drawCoins();
  mansa.draw();
  drawParticles();
  // Score overlay
  ctx.fillStyle='{theme_colors['gold']}66';
  ctx.font='bold 14px Cairo,serif';
  ctx.fillText('🪙 '+score, W-80, 24);

  animId = requestAnimationFrame(loop);
}}

function die() {{
  state='dead';
  cancelAnimationFrame(animId);
  drawBackground();
  mansa.draw();
  ctx.fillStyle='rgba(0,0,0,0.65)';
  ctx.fillRect(0,0,W,H);
  ctx.fillStyle='{theme_colors['gold_hi']}';
  ctx.font='bold 32px Cairo,serif';
  ctx.textAlign='center';
  ctx.fillText('{'انتهت اللعبة · Game Over' if use_ar_g else 'Game Over ☽'}', W/2, H/2-20);
  ctx.font='18px Cairo,serif';
  ctx.fillStyle='{theme_colors['text']}';
  ctx.fillText('{'قطع الذهب التي جمعتها' if use_ar_g else 'Gold collected'}: '+score+' 🪙', W/2, H/2+18);
  ctx.textAlign='left';
  document.getElementById('startBtn').textContent='▶ {'إعادة اللعب' if use_ar_g else 'Play Again'}';
  reportScore(score);
}}

function startGame() {{
  cancelAnimationFrame(animId);
  state='running';
  score=0; lives=3; frame=0; gameSpeed=4;
  obstacles=[]; coins=[]; particles=[];
  mansa.y=GROUND; mansa.vy=0; mansa.jumping=false;
  document.getElementById('score').textContent=0;
  document.getElementById('lives').textContent=3;
  document.getElementById('speed').textContent='1x';
  document.getElementById('msg').textContent='';
  document.getElementById('startBtn').textContent='🔄 {'إعادة' if use_ar_g else 'Restart'}';
  loop();
}}

// Controls
document.addEventListener('keydown', e=>{{
  if(e.code==='Space'||e.code==='ArrowUp') {{
    e.preventDefault();
    if(state==='running') mansa.jump();
    else if(state==='idle'||state==='dead') startGame();
  }}
}});
canvas.addEventListener('click', ()=>{{
  if(state==='running') mansa.jump();
  else startGame();
}});
canvas.addEventListener('touchstart', e=>{{
  e.preventDefault();
  if(state==='running') mansa.jump();
  else startGame();
}}, {{passive:false}});
</script>
</body>
</html>"""

    st.components.v1.html(game_html, height=380, scrolling=False)

    # Score sync hint
    st.markdown(f"""
    <div style='background:{C['card']};border:1px solid {C['border']};border-radius:4px;
                padding:10px 16px;margin-top:8px;text-align:center;'>
      <div style='font-size:12px;color:{C['muted']};'>
        {'⬆ اضغط SPACE أو انقر للقفز · اجمع القطع الذهبية · كل 10 قطع = 3 أسئلة مجانية' if use_ar_g else '⬆ SPACE or Click to jump · Collect gold coins · Every 10 coins = 3 free AI quiz questions'}
      </div>
    </div>""", unsafe_allow_html=True)

    # ── AI Quiz section — unlocked by game score ──────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    total_q = st.session_state["game_score"] // 10 * 3
    st.markdown(f"<div class='section-label'>{'🎓 أسئلة مفتوحة بالذهب · '+str(total_q)+' سؤال' if use_ar_g else '🎓 Gold-Unlocked Quiz Questions · '+str(total_q)+' available'}</div>", unsafe_allow_html=True)

    if total_q == 0:
        st.info("🪙 " + ("اجمع 10 قطع ذهب في اللعبة لفتح 3 أسئلة مجانية مع مستشار الذكاء الاصطناعي!" if use_ar_g else "Collect 10 gold coins in the game to unlock 3 free AI advisor questions!"))
    else:
        used_q = len(st.session_state["game_quiz_answers"])
        remaining = total_q - used_q
        st.markdown(f"""<div style='font-family:{C['font_m']},monospace;font-size:13px;color:{C['green']};margin-bottom:12px;'>
          ✅ {remaining} {'سؤال متبقٍّ' if use_ar_g else 'questions remaining'} / {total_q} {'مفتوح' if use_ar_g else 'unlocked'}</div>""",
          unsafe_allow_html=True)

        quiz_placeholder = "اسأل أي شيء عن الذهب..." if use_ar_g else "Ask anything about gold..."
        quiz_input = st.text_input("🎓 " + ("سؤالك المفتوح بالذهب" if use_ar_g else "Your Gold-Unlocked Question"), 
                                    placeholder=quiz_placeholder, key="quiz_q")
        if st.button("🚀 " + ("إرسال السؤال المجاني" if use_ar_g else "Submit Free Question"), key="quiz_send"):
            if quiz_input.strip() and remaining > 0:
                # Rule-based answer — no API needed
                with st.spinner("🤔..."):
                    # Simple keyword-based answer for quiz
                    q_lower = quiz_input.lower()
                    gold_p  = g_ref
                    if any(w in q_lower for w in ["buy","شراء","purchase"]):
                        ans = f"Based on current data: Gold at ${gold_p:,.2f}. RSI={ta_data.get('rsi',50):.0f}. {'Oversold — consider buying.' if (ta_data.get('rsi') or 50)<40 else 'Neutral — wait for dip.'}"
                    elif any(w in q_lower for w in ["price","سعر"]):
                        ans = f"Gold is currently ${gold_p:,.2f}/oz (24K). Today: {live['gold']['pct']:+.2f}%."
                    elif any(w in q_lower for w in ["rsi"]):
                        rsi_v = ta_data.get('rsi') or 50
                        ans = f"RSI(14) = {rsi_v:.1f}. {'Oversold 🟢' if rsi_v<40 else 'Overbought 🔴' if rsi_v>68 else 'Neutral 🟡'}."
                    elif any(w in q_lower for w in ["support","dعم","resistance","مقاومة"]):
                        ans = (f"Support: ${(ta_data.get('bb_l') or gold_p*0.98):,.0f} | "
                               f"Resistance: ${(ta_data.get('bb_u') or gold_p*1.02):,.0f} | "
                               f"52W High: ${(ta_data.get('hi52') or gold_p):,.0f}")
                    else:
                        ans = f"Gold at ${gold_p:,.2f}. VIX={live['vix']['price']:.1f}. DXY={live['dxy']['price']:.2f}. {'Bullish signals.' if live['gold']['pct']>0 else 'Bearish signals.'}"
                qkey = f"q_{len(st.session_state['game_quiz_answers'])}"
                st.session_state["game_quiz_answers"][qkey] = {"q":quiz_input,"a":ans}
                st.rerun()
            elif remaining == 0:
                st.warning("🪙 " + ("لقد استنفدت أسئلتك! العب مرة أخرى لفتح المزيد." if use_ar_g else "All questions used! Play again to unlock more."))

        # Show previous answers
        for qk, qa in list(st.session_state["game_quiz_answers"].items())[-5:]:
            st.markdown(f"""
            <div style='background:{C['card2']};border:1px solid {C['gold']}33;border-radius:6px;
                        padding:14px 16px;margin-bottom:8px;'>
              <div style='font-size:13px;font-weight:700;color:{C['gold']};margin-bottom:6px;'>❓ {qa['q']}</div>
              <div style='font-size:13px;color:{C['text']};line-height:1.6;'>🤖 {qa['a']}</div>
            </div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: SETTINGS
# ═══════════════════════════════════════════════════════════════════════════════
elif nav == L["nav_settings"]:
    ph(L["settings"])
    col_l, col_r = st.columns(2, gap="large")

    with col_l:
        # Theme
        st.markdown("<div class='settings-card'>",unsafe_allow_html=True)
        st.markdown(f"<div class='settings-title'>🎨 {L['design_theme']}</div>",unsafe_allow_html=True)
        for tn,tc in THEMES.items():
            active_tag = " ← active" if tn==st.session_state["theme"] else ""
            st.markdown(f"""
            <div style='background:{tc['card2']};border:1px solid {tc['gold']}{"88" if tn==st.session_state['theme'] else "33"};
                        border-radius:3px;padding:9px 12px;margin-bottom:5px;'>
              <span style='font-size:16px;'>{tc['brand']}</span>
              <span style='font-family:{tc['font_h']},serif;font-size:10px;color:{tc['gold_pale']};margin-left:8px;'>
                {tn}{active_tag}
              </span>
            </div>""",unsafe_allow_html=True)
        t_sel = st.radio(L["design_theme"], list(THEMES.keys()),
            index=list(THEMES.keys()).index(st.session_state["theme"]),label_visibility="collapsed")
        if t_sel != st.session_state["theme"]:
            st.session_state["theme"]=t_sel; st.rerun()
        st.markdown("</div>",unsafe_allow_html=True)

        # Weight
        st.markdown("<div class='settings-card'>",unsafe_allow_html=True)
        st.markdown(f"<div class='settings-title'>⚖ {L['weight_unit']}</div>",unsafe_allow_html=True)
        u_sel=st.radio(L["weight_unit"],list(UNITS.keys()),
            index=list(UNITS.keys()).index(st.session_state["unit"]),label_visibility="collapsed")
        st.session_state["unit"]=u_sel
        st.markdown(f"""<div style='padding:8px 12px;background:{C['card']};border:1px solid {C['border']};border-radius:3px;margin-top:8px;'>
          <div class='stat-label'>24K/oz → {UNITS[u_sel]['symbol']}</div>
          <div style='font-family:{C['font_m']},monospace;font-size:16px;color:{C['gold_hi']};'>
            ${g_ref*UNITS[u_sel]['factor']:,.5f}
          </div></div>""",unsafe_allow_html=True)
        st.markdown("</div>",unsafe_allow_html=True)

        # Purity
        st.markdown("<div class='settings-card'>",unsafe_allow_html=True)
        st.markdown(f"<div class='settings-title'>💎 {L['purity']}</div>",unsafe_allow_html=True)
        p_sel=st.radio(L["purity"],list(PURITIES.keys()),
            index=list(PURITIES.keys()).index(st.session_state["purity"]),label_visibility="collapsed")
        st.session_state["purity"]=p_sel
        pc=PURITIES[p_sel]
        st.markdown(f"""<div style='padding:8px 12px;background:{C['card']};border:1px solid {C['border']};border-radius:3px;margin-top:8px;'>
          <div class='stat-label'>{pc['label']} ({pc['fine']}‰)</div>
          <div style='font-family:{C['font_m']},monospace;font-size:16px;color:{C['gold_hi']};'>
            ${g_ref*pc['mult']:,.2f} / oz t
          </div></div>""",unsafe_allow_html=True)
        st.markdown("</div>",unsafe_allow_html=True)

        # Display
        st.markdown("<div class='settings-card'>",unsafe_allow_html=True)
        st.markdown(f"<div class='settings-title'>🖥 {L['display_prefs']}</div>",unsafe_allow_html=True)
        st.session_state["show_purity_table"]=st.checkbox(L["show_purity_table"],value=st.session_state.get("show_purity_table",True))
        st.session_state["auto_refresh"]=st.checkbox(L["auto_refresh"],value=st.session_state.get("auto_refresh",False))
        per_opts=["1mo","3mo","6mo","1y","2y","5y"]
        st.session_state["period"]=st.selectbox(L["default_period"],per_opts,
            index=per_opts.index(st.session_state.get("period","1y")))
        st.markdown("</div>",unsafe_allow_html=True)

        # Stocks
        st.markdown("<div class='settings-card'>",unsafe_allow_html=True)
        st.markdown(f"<div class='settings-title'>📊 {L['active_stocks']}</div>",unsafe_allow_html=True)
        ns=list(st.session_state.get("active_stocks",[]))
        for sn in STOCK_OPTIONS:
            v=st.checkbox(f"{sn} ({STOCK_OPTIONS[sn]})",value=(sn in ns),key=f"stk_{sn}")
            if v and sn not in ns: ns.append(sn)
            if not v and sn in ns: ns.remove(sn)
        st.session_state["active_stocks"]=ns
        st.markdown("</div>",unsafe_allow_html=True)

    with col_r:
        # Primary market
        st.markdown("<div class='settings-card'>",unsafe_allow_html=True)
        st.markdown(f"<div class='settings-title'>🏠 {L['primary_market']}</div>",unsafe_allow_html=True)
        pm_sel=st.selectbox(L["primary_market"],list(MARKETS.keys()),
            index=list(MARKETS.keys()).index(st.session_state["primary_mkt"]),label_visibility="collapsed")
        st.session_state["primary_mkt"]=pm_sel
        pm2=MARKETS[pm_sel]; pm2p,_=mkt_price(g_ref,pm2,st.session_state["purity"])
        st.markdown(f"""<div style='padding:8px 12px;background:{C['card']};border:1px solid {C['gold']}55;border-radius:3px;margin-top:8px;'>
          <div class='stat-label'>{pm2['flag']} {pm_sel}</div>
          <div style='font-family:{C['font_m']},monospace;font-size:16px;color:{C['gold_hi']};'>
            {pm2p:,.3f} {pm2['currency']} / {pm2['unit_label']}
          </div></div>""",unsafe_allow_html=True)
        st.markdown("</div>",unsafe_allow_html=True)

        # Active markets
        st.markdown("<div class='settings-card'>",unsafe_allow_html=True)
        st.markdown(f"<div class='settings-title'>✅ {L['active_markets']}</div>",unsafe_allow_html=True)
        arab_flags={"🇯🇴","🇸🇦","🇦🇪","🇪🇬","🇰🇼","🇶🇦","🇧🇭","🇴🇲","🇱🇧","🇮🇶","🇹🇷"}
        arab_keys=[k for k in MARKETS if MARKETS[k]["flag"] in arab_flags]
        global_keys=[k for k in MARKETS if k not in arab_keys]
        na=list(st.session_state["active_mkts"])
        st.markdown(f"<div style='font-size:9px;letter-spacing:.2em;color:{C['gold']};margin-bottom:5px;'>{L['arab_markets'].upper()}</div>",unsafe_allow_html=True)
        for mk in arab_keys:
            mi=MARKETS[mk]; v=st.checkbox(f"{mi['flag']} {mk}",value=(mk in na),key=f"chk_{mk}")
            if v and mk not in na: na.append(mk)
            if not v and mk in na: na.remove(mk)
        st.markdown(f"<div style='font-size:9px;letter-spacing:.2em;color:{C['blue']};margin:8px 0 5px;'>{L['intl_markets'].upper()}</div>",unsafe_allow_html=True)
        for mk in global_keys:
            mi=MARKETS[mk]; v=st.checkbox(f"{mi['flag']} {mk}",value=(mk in na),key=f"chk_{mk}")
            if v and mk not in na: na.append(mk)
            if not v and mk in na: na.remove(mk)
        st.session_state["active_mkts"]=na
        st.markdown("</div>",unsafe_allow_html=True)

    # Conversion table
    st.markdown(f"<div class='section-label'>{L['conversion_ref']} (24K USD)</div>",unsafe_allow_html=True)
    rows=[]
    for un,uc in UNITS.items():
        row={"Unit":un,"Symbol":uc["symbol"]}
        for pn,pc2 in PURITIES.items():
            row[pc2["label"]]=f"${g_ref*uc['factor']*pc2['mult']:,.5f}"
        rows.append(row)
    st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True)

    # ── Feature Information Cards ─────────────────────────────────────────────
    st.markdown("<br>",unsafe_allow_html=True)
    use_ar_s = st.session_state["lang"].startswith("ال") or st.session_state["lang"].startswith("اردو")
    st.markdown(f"<div class='section-label'>📚 {'معلومات المؤشرات وعلاقتها بالذهب' if use_ar_s else 'Feature Information · History · Relationships · Signal'}</div>",unsafe_allow_html=True)

    FEATURE_INFO = [
        {
            "name": "Gold Price / سعر الذهب",
            "icon": "🥇",
            "value": f"${g_ref:,.2f}",
            "unit": "USD/oz",
            "signal_fn": lambda: ("BUY" if live["gold"]["pct"] > 0.3 else ("SELL" if live["gold"]["pct"] < -0.3 else "HOLD"),
                                   live["gold"]["pct"]),
            "history_en": "Gold has been valued for over 5,000 years. Ancient Egyptians, Romans and Islamic civilisations used it as currency and a store of wealth. The gold standard dominated global finance until 1971.",
            "history_ar": "قُدِّر الذهب منذ أكثر من 5000 عام. استخدمه المصريون والرومان والحضارات الإسلامية عملةً ومخزنًا للثروة. سيطر معيار الذهب على المالية العالمية حتى عام 1971.",
            "relation_en": "Gold is the base asset of this platform. All other indicators are measured relative to gold to assess overvaluation or undervaluation.",
            "relation_ar": "الذهب هو الأصل الأساسي لهذه المنصة. تُقاس جميع المؤشرات الأخرى بالنسبة إليه لتقييم ما إذا كان مُبالغًا في تقييمه أو مُقلَّلًا منه.",
        },
        {
            "name": "S&P 500 / مؤشر S&P 500",
            "icon": "📈",
            "value": f"{live['spx']['price']:,.0f}",
            "unit": "pts",
            "signal_fn": lambda: ("SELL" if live["spx"]["pct"] > 1 else ("BUY" if live["spx"]["pct"] < -1 else "HOLD"),
                                   live["spx"]["pct"]),
            "history_en": "The S&P 500 tracks 500 large US companies since 1957. It is the world's most followed stock index and a proxy for global investor risk appetite.",
            "history_ar": "يتتبع مؤشر S&P 500 أداء 500 شركة أمريكية كبرى منذ عام 1957. وهو المؤشر الأكثر متابعةً في العالم وبارومتر شهية المستثمرين للمخاطرة.",
            "relation_en": "When S&P rises strongly, investors prefer stocks over gold (risk-on). When S&P falls sharply, gold benefits as a safe haven (risk-off). Inverse correlation ~60%.",
            "relation_ar": "عندما يرتفع S&P بقوة، يفضّل المستثمرون الأسهم على الذهب. وعند انخفاضه الحاد، يستفيد الذهب كملاذ آمن. الارتباط العكسي نحو 60%.",
        },
        {
            "name": "CPI / مؤشر أسعار المستهلك",
            "icon": "🧾",
            "value": "314.0",
            "unit": "index",
            "signal_fn": lambda: ("BUY", 0.4),
            "history_en": "The Consumer Price Index measures inflation since 1913. Created by the US Bureau of Labor Statistics, it tracks the price of a basket of everyday goods and services.",
            "history_ar": "يقيس مؤشر أسعار المستهلك التضخم منذ عام 1913. أنشأه مكتب إحصاءات العمل الأمريكي لتتبع أسعار سلة من السلع والخدمات اليومية.",
            "relation_en": "Gold is the classic inflation hedge. When CPI rises above 3%, gold historically outperforms most asset classes. Rising CPI = bullish for gold.",
            "relation_ar": "الذهب هو التحوط الكلاسيكي ضد التضخم. عندما يتجاوز CPI 3٪، يتفوق الذهب تاريخيًا على معظم فئات الأصول. ارتفاع CPI = إشارة صعودية للذهب.",
        },
        {
            "name": "EFFR / معدل الفائدة الفيدرالي",
            "icon": "🏦",
            "value": "4.33%",
            "unit": "%",
            "signal_fn": lambda: ("SELL", -0.5),
            "history_en": "The Effective Federal Funds Rate is set by the US Federal Reserve since 1954. It is the overnight lending rate between US banks and the anchor of global interest rates.",
            "history_ar": "حدّد الاحتياطي الفيدرالي الأمريكي معدل الفائدة الفيدرالي الفعّال منذ عام 1954. وهو سعر الإقراض الليلي بين البنوك الأمريكية ومرساة أسعار الفائدة العالمية.",
            "relation_en": "Rising interest rates increase the opportunity cost of holding gold (which pays no yield). High EFFR = bearish for gold. Historically, gold rallies when the Fed pivots to cuts.",
            "relation_ar": "رفع أسعار الفائدة يزيد من تكلفة الفرصة البديلة لحيازة الذهب. EFFR مرتفع = ضغط هبوطي على الذهب. تاريخيًا، يرتفع الذهب عند تحوّل الفيدرالي نحو خفض الفائدة.",
        },
        {
            "name": "USD Index (DXY) / مؤشر الدولار",
            "icon": "💵",
            "value": f"{live['dxy']['price']:,.2f}",
            "unit": "index",
            "signal_fn": lambda: ("BUY" if live["dxy"]["pct"] < -0.3 else ("SELL" if live["dxy"]["pct"] > 0.3 else "HOLD"),
                                   -live["dxy"]["pct"]),
            "history_en": "The DXY index was created in 1973 after the Bretton Woods collapse. It measures the US dollar against a basket of 6 currencies (EUR, JPY, GBP, CAD, SEK, CHF).",
            "history_ar": "أُنشئ مؤشر DXY عام 1973 إثر انهيار اتفاقية بريتون وودز. يقيس قيمة الدولار الأمريكي مقابل سلة من ست عملات رئيسية.",
            "relation_en": "Gold is priced in USD globally — so a weaker dollar makes gold cheaper for foreign buyers, driving demand up. DXY and Gold have ~80% inverse correlation.",
            "relation_ar": "يُسعَّر الذهب بالدولار عالميًا، لذا ضعف الدولار يجعله أرخص للمشترين الأجانب مما يرفع الطلب. الارتباط العكسي بين DXY والذهب نحو 80%.",
        },
        {
            "name": "VIX / مؤشر الخوف",
            "icon": "😨",
            "value": f"{live['vix']['price']:,.2f}",
            "unit": "index",
            "signal_fn": lambda: ("BUY" if live["vix"]["price"] > 20 else "HOLD",
                                   (live["vix"]["price"]-15)/15*100),
            "history_en": "The CBOE Volatility Index was launched in 1993. Often called the 'Fear Index', it measures expected 30-day volatility of the S&P 500 using options prices.",
            "history_ar": "أُطلق مؤشر التقلب CBOE عام 1993. يُعرف بـ'مؤشر الخوف' ويقيس التقلب المتوقع للسوق خلال 30 يومًا بناءً على أسعار الخيارات.",
            "relation_en": "When VIX spikes above 25-30, fear dominates markets and investors flee to gold as a safe haven. VIX > 30 historically marks excellent gold entry points.",
            "relation_ar": "عندما يتجاوز VIX 25-30، يسود الخوف الأسواق ويلجأ المستثمرون إلى الذهب كملاذ آمن. VIX فوق 30 يمثّل تاريخيًا نقاط دخول ممتازة للذهب.",
        },
        {
            "name": "Silver / الفضة",
            "icon": "🪙",
            "value": f"${live['silver']['price']:,.2f}",
            "unit": "USD/oz",
            "signal_fn": lambda: ("BUY" if live["silver"]["pct"] > 0.3 else ("SELL" if live["silver"]["pct"] < -0.3 else "HOLD"),
                                   live["silver"]["pct"]),
            "history_en": "Silver has been used as currency for over 4,000 years, preceding gold in some ancient economies. The Gold-Silver ratio has been tracked since ancient Rome.",
            "history_ar": "استُخدمت الفضة عملةً منذ أكثر من 4000 عام، وسبقت الذهب في بعض الاقتصادات القديمة. تُتابَع نسبة الذهب إلى الفضة منذ روما القديمة.",
            "relation_en": "Gold/Silver ratio above 80 means gold is relatively expensive vs silver. When both metals rise together, it signals broad precious metals demand — very bullish for gold.",
            "relation_ar": "نسبة ذهب/فضة فوق 80 تعني أن الذهب باهظ نسبيًا. عندما يرتفع المعدنان معًا، يُشير ذلك إلى طلب واسع على المعادن الثمينة — إشارة صعودية قوية جدًا للذهب.",
        },
        {
            "name": "Oil / النفط الخام",
            "icon": "🛢️",
            "value": f"${live['oil']['price']:,.2f}",
            "unit": "USD/bbl",
            "signal_fn": lambda: ("BUY" if live["oil"]["pct"] > 1 else ("HOLD" if live["oil"]["pct"] > -1 else "SELL"),
                                   live["oil"]["pct"]*0.5),
            "history_en": "Modern crude oil markets began in 1859 in Pennsylvania. Oil became the world's most traded commodity after WWII and is priced in USD, giving it deep links to gold.",
            "history_ar": "بدأت أسواق النفط الخام الحديثة عام 1859 في بنسلفانيا. أصبح النفط أكثر السلع تداولًا بعد الحرب العالمية الثانية ويُسعَّر بالدولار مما يربطه بالذهب.",
            "relation_en": "Rising oil signals inflation risk, which is bullish for gold. Both commodities rise during geopolitical crises. Gold/Oil ratio above 25 suggests gold is expensive vs oil.",
            "relation_ar": "ارتفاع النفط يُشير إلى مخاطر التضخم وهو إشارة صعودية للذهب. ترتفع السلعتان معًا في أوقات الأزمات الجيوسياسية. نسبة ذهب/نفط فوق 25 تعني أن الذهب مُكلف نسبيًا.",
        },
    ]

    for i in range(0, len(FEATURE_INFO), 4):
        row_feats = FEATURE_INFO[i:i+4]
        f_cols = st.columns(4)
        for fc, feat in zip(f_cols, row_feats):
            signal, pct = feat["signal_fn"]()
            sig_col = C["green"] if signal=="BUY" else (C["red"] if signal=="SELL" else C["muted"])
            sig_icon= "▲" if signal=="BUY" else ("▼" if signal=="SELL" else "◆")
            hist_txt = feat["history_ar"] if use_ar_s else feat["history_en"]
            rel_txt  = feat["relation_ar"] if use_ar_s else feat["relation_en"]
            with fc:
                with st.expander(f"{feat['icon']} {feat['name'].split('/')[0].strip()}"):
                    st.markdown(f"""
                    <div style='text-align:center;padding:8px 0;'>
                      <div style='font-family:{C['font_m']},monospace;font-size:22px;color:{C['gold_hi']};'>{feat['value']}</div>
                      <div style='font-size:10px;color:{C['muted']};'>{feat['unit']}</div>
                      <div style='font-family:{C['font_h']},serif;font-size:13px;font-weight:700;
                                  color:{sig_col};margin-top:6px;'>{sig_icon} {signal}</div>
                    </div>
                    <hr style='border-color:{C['border']};margin:6px 0;'>
                    <div style='font-size:12px;color:{C['muted']};font-weight:700;margin-bottom:4px;'>
                      {'📖 التاريخ' if use_ar_s else '📖 History'}
                    </div>
                    <div style='font-size:12px;color:{C['text']};line-height:1.6;margin-bottom:8px;'>
                      {hist_txt}
                    </div>
                    <div style='font-size:12px;color:{C['muted']};font-weight:700;margin-bottom:4px;'>
                      {'🔗 العلاقة بالذهب' if use_ar_s else '🔗 Relation to Gold'}
                    </div>
                    <div style='font-size:12px;color:{C['text']};line-height:1.6;'>
                      {rel_txt}
                    </div>""", unsafe_allow_html=True)
        st.markdown("<br>",unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# FOOTER
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("<div class='mansa-divider'></div>",unsafe_allow_html=True)
_foot_logo = get_logo_svg(st.session_state["theme"], width=80)
st.markdown(f"""
<div style='display:flex;justify-content:space-between;align-items:center;padding:.5rem 0;flex-wrap:wrap;gap:8px;'>
  <div style='display:flex;align-items:center;gap:12px;'>
    {_foot_logo}
    <div>
      <div style='font-family:{C['font_h']},serif;font-size:9px;letter-spacing:.2em;color:{C['dim']};'>
        {L['app_name']} · {L['gold_intelligence']}
      </div>
      <div style='font-family:{C['font_b']},serif;font-size:9px;color:{C['dim']};font-style:italic;margin-top:2px;'>
        Inspired by Mansa Musa · The Golden King of Mali · 1312 CE
      </div>
    </div>
  </div>
  <span style='font-family:{C['font_b']},serif;font-size:11px;font-style:italic;color:{C['dim']};'>
    Yahoo Finance · ~15 min · {L['not_financial']} · {datetime.datetime.now().year}
  </span>
</div>""",unsafe_allow_html=True)
