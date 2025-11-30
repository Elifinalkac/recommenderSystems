"""Birliktelik Kuralı Öğrenimi (Association Rule Learning - ARL)"""
# !pip install mlxtend  <- Bu kütüphane ARL algoritmalarını barındırır (Apriori).
import pandas as pd

# Pandas'ın çıktıları ekranda kesmeden göstermesi için ayarlar yapıyoruz:
pd.set_option('display.max_columns', None)  # Tüm sütunları göster
pd.set_option('display.width', 500)         # Genişlik 500 olsun, satır kırılmasın
pd.set_option('display.expand_frame_repr', False) # Çerçeveye sığdırmaya çalışma, olduğu gibi bas.

# İşin beyni olan kütüphaneler:
from mlxtend.frequent_patterns import apriori, association_rules

# df_ değişkenine atıyoruz ki, orijinal veri bozulmasın, df kopyası üzerinde çalışalım.
df_ = pd.read_excel("online_retail_II.xlsx", sheet_name="Year 2010-2011")
df = df_.copy()

df.head()
df.describe().T  # İstatistiksel özet (Ortalama fiyat, miktar vs.)
df.isnull().sum() # Eksik değer var mı? (Description ve Customer ID'de olabilir)
df.shape # Kaç satır, kaç sütun var?

"""
retail_data_prep fonksiyonu bir "temizlik robotu" gibi çalışır.

Neden Temizliyoruz?

İadeler: Fatura numarasında (Invoice) 'C' harfi varsa (Cancelled), bu bir iadedir. İade edilen bir ürünün birliktelik kuralını bozmasını istemeyiz.

Eksik Veri: Ürün tanımı (Description) olmayan satırlar işimize yaramaz.

Aykırı Değerler: Biri yanlışlıkla 1.000.000 tane ürün aldıysa veya fiyatı aşırı yüksek girdiyse, bu istatistiğimizi bozar. Bunları baskılamalıyız.
"""

"""
Aykırı Değerleri Yakalama ve Baskılama Fonksiyonları
Buradaki mantık şudur: Verinin %99'unu kapsayan bir aralık belirle. Bu aralığın dışına taşan (çok büyük veya çok küçük) değerleri, o sınıra eşitle (baskıla).
"""

def outlier_thresholds(dataframe, variable):
    # Verinin %1'lik ve %99'luk dilimlerini bul
    quartile1 = dataframe[variable].quantile(0.01)
    quartile3 = dataframe[variable].quantile(0.99)
    interquantile_range = quartile3 - quartile1

    # Alt ve Üst sınırları hesapla (Formül: Q3 + 1.5 * IQR)
    up_limit= quartile3 + 1.5* interquantile_range
    low_limit = quartile1 -1.5*interquantile_range
    return low_limit, up_limit

def replace_with_thresholds(dataframe, variable):
    low_limit, up_limit = outlier_thresholds(dataframe,variable)
    # Eğer sınırın altında kalan varsa, alt sınıra eşitle
    dataframe.loc[(dataframe[variable] < low_limit), variable] = low_limit

    # Eğer sınırın üstüne çıkan varsa, üst sınıra eşitle (Örn: 10.000'i 500 yap)
    dataframe.loc[(dataframe[variable] > up_limit), variable] = up_limit


def retail_data_prep(dataframe):
    dataframe.dropna(inplace=True)

    dataframe["Quantity"] = dataframe["Quantity"].astype(float)
    dataframe["Price"] = dataframe["Price"].astype(float)

    dataframe = dataframe[~dataframe["Invoice"].str.contains("C", na=False)]
    dataframe = dataframe[dataframe["Quantity"] > 0]
    dataframe = dataframe[dataframe["Price"] > 0]

    replace_with_thresholds(dataframe, "Quantity")
    replace_with_thresholds(dataframe, "Price")
    return dataframe

df = retail_data_prep(df)

"""
ARL Veri Yapısını Hazırlama (Büyü Burada Başlıyor!)Algoritmanın (Apriori) dili şudur: "Bana satırlarda Fatura Numaraları (Sepetler), sütunlarda Ürünler olsun. Eğer o sepetin içinde o ürün varsa 1, yoksa 0 yaz.
"Bizim verimiz şu an alt alta (Tidy format). Bunu bir matrise çevirmemiz lazım.
Hedeflenen Tablo (Invoice-Product Matrix):
Invoice  Ekmek  Süt  Bira  Bez  
Fatura_1  1      1    0     0
Fatura_2  0      1    1     1
"""

df_fr=df[df['Country'] =="France"]

"""Kodun yaptığı büyü unstack ve groupby işlemidir."""
def create_invoice_product_df(dataframe, id=False):
    # Eğer id=True ise StockCode'a göre, değilse Description'a göre grupla
    if id:
        # 1. Adım: Grupla ve toplamları al
        # 2. Adım: unstack() ile pivot hale getir (ürünler sütun olsun)
        # 3. Adım: fillna(0) ile boşlukları (alınmayan ürünleri) 0 yap
        temp_df = dataframe.groupby(['Invoice', "StockCode"])['Quantity'].sum().unstack().fillna(0)
    else:
        temp_df = dataframe.groupby(['Invoice', 'Description'])['Quantity'].sum().unstack().fillna(0)

    # 4. Adım: .map() kullanarak 0'dan büyük her şeyi 1, diğerlerini 0 yap (Binary dönüşüm)
    # ESKİSİ: .applymap(lambda x: 1 if x > 0 else 0)
    # YENİSİ: .map(lambda x: 1 if x > 0 else 0)
    return temp_df.map(lambda x: 1 if x > 0 else 0)

fr_inv_pro_df = create_invoice_product_df(df_fr, id=True)

"""
Şimdi elimizde satırlarda faturalar, sütunlarda ürün kodları olan devasa bir "1 ve 0" tablosu var.

Yardımcı Fonksiyon: ID'den İsim Bulma Kodlarla çalışıyoruz ama "22492" kodlu ürün neydi? Bunu öğrenmek için bir fonksiyon:
"""

def check_id(dataframe,stock_code):
    product_name = dataframe[dataframe["StockCode"] == stock_code][["Description"]].values[0].tolist()
    print(product_name)


"""
Birliktelik Kurallarının Çıkarılması 
Şimdi Apriori algoritmasını sahneye çağırıyoruz.

Sık Görülen Ürün Kümelerini Bul (Frequent Itemsets): 
"Hangi ürünler veya ürün grupları, tüm alışverişlerin en az %1'inde (min_support=0.01) görülüyor?"
"""
# Önce veri setini True/False tipine çeviriyoruz (Hız ve Uyarıyı kaldırmak için)
fr_inv_pro_df_bool = fr_inv_pro_df.astype(bool)

# Şimdi apriori'ye boolean veri setini veriyoruz
frequent_itemsets = apriori(fr_inv_pro_df_bool,
                            min_support=0.01,
                            use_colnames=True)

# Sonuçları kontrol et
print(frequent_itemsets.sort_values("support", ascending=False).head())

"""
Kuralları Çıkar (Association Rules): "Bulduğun bu sık kümelerden bana bir hikaye çıkar. Destek (Support) değerini baz al."
"""

rules = association_rules(frequent_itemsets,
                          metric="support",
                          min_threshold=0.01)
print(rules[(rules["support"]>0.05) & (rules["confidence"]>0.1) & (rules["lift"]>5)])

"""
Ürün Önerme (Recommender System)
Şimdi bir senaryo kuralım. Bir kullanıcı web sitesinde sepetine bir ürün attı. Ürün ID'si: 22492. Sistem hemen ona "Bunu alanlar şunları da aldı" diyecek.

Algoritma şöyle çalışır:

Sepetteki ürünün ID'sini al.

Kurallar tablosunda (rules), antecedents (öncüller) kısmında bu ID'nin olduğu satırları bul.

Bu satırları Lift değerine göre büyükten küçüğe sırala (En güçlü ilişki en üstte olsun).

consequents (ardıllar) kısmındaki ürünleri müşteriye öner.
"""


def arl_recommender(rules_df, product_id, rec_count=1):
    # Kuralları Lift'e göre sırala
    sorted_rules = rules_df.sort_values("lift", ascending=False)
    recommendation_list = []

    # Sıralanmış kuralları tek tek gez
    for i, product in enumerate(sorted_rules["antecedents"]):
        # antecedent bir liste (frozenset) olarak gelir, içinde gez
        for j in list(product):
            if j == product_id:  # Eğer kurallardaki ürün, sepetteki ürünse:
                # Karşısındaki ürünü (consequent) öneri listesine ekle
                recommendation_list.append(list(sorted_rules.iloc[i]["consequents"])[0])

    # İstenen sayıda öneriyi döndür (ilk 1, ilk 2 vs.)
    return recommendation_list[0:rec_count]

"""
Ürün ID: 22492 (Bakalım neymiş? check_id ile bakıyoruz -> MINI PAINT SET VINTAGE) Bu boya setini alan kişiye ne önerelim?
"""
print(arl_recommender(rules, 22492, 1))
"""
"Vintage Boya Seti alanlar, genellikle Sirk Temalı Yara Bandı Kutusu da alıyormuş." Ve bu öneri lift değeri en yüksek olduğu için matematiksel olarak kanıtlanmış bir ilişki!
"""