import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Настройка отображения
pd.set_option('display.max_columns', None)
pd.set_option('display.float_format', lambda x: '%.2f' % x)

# Загрузка данных
df = pd.read_csv('city_clients_real.csv')

# =============================================================================
# 1. ПЕРВИЧНЫЙ АНАЛИЗ ДАННЫХ
# =============================================================================

print("=" * 80)
print("1. ПЕРВИЧНЫЙ АНАЛИЗ ДАННЫХ")
print("=" * 80)

# Размер датасета
print(f"\n📊 Размер датасета: {df.shape[0]} строк, {df.shape[1]} столбцов")
print(f"📝 Всего записей в датасете: {len(df)}")

# Типы данных
print(f"\n📋 Типы данных в датасете:")
print(df.dtypes.value_counts())

# =============================================================================
# 2. ПРОВЕРКА ДУБЛИКАТОВ
# =============================================================================

print("\n" + "=" * 80)
print("2. ПРОВЕРКА ДУБЛИКАТОВ")
print("=" * 80)

duplicates_by_id = df.duplicated(subset=['party_rk']).sum()
print(f"\n🔍 Дубликатов по party_rk (ID клиента): {duplicates_by_id}")
print(f"   {'⚠️ Найдены дубликаты!' if duplicates_by_id > 0 else '✅ Дубликатов нет'}")

full_duplicates = df.duplicated().sum()
print(f"\n🔍 Полных дубликатов строк: {full_duplicates}")
print(f"   {'⚠️ Найдены дубликаты!' if full_duplicates > 0 else '✅ Дубликатов нет'}")

# Удаление дубликатов
if full_duplicates > 0:
    df = df.drop_duplicates()
    print(f"\n🗑️ После удаления дубликатов: {df.shape[0]} строк")

# =============================================================================
# 3. АНАЛИЗ ПРОПУСКОВ
# =============================================================================

print("\n" + "=" * 80)
print("3. АНАЛИЗ ПРОПУСКОВ")
print("=" * 80)

# Количество пропусков в каждом столбце
missing_by_column = df.isnull().sum()
missing_by_column_pct = (missing_by_column / len(df) * 100).round(2)

missing_data = pd.DataFrame({
    'Кол-во пропусков': missing_by_column,
    'Доля_%': missing_by_column_pct
})
missing_data = missing_data[missing_data['Кол-во пропусков'] > 0].sort_values('Кол-во пропусков', ascending=False)

print(f"\n📊 Столбцы с пропусками (всего {len(missing_data)} из {len(df.columns)}):")
print(missing_data)

# Клиенты с пропусками
clients_with_missing = df.isnull().any(axis=1).sum()
print(f"\n👥 Клиентов с хотя бы одним пропуском: {clients_with_missing} ({clients_with_missing/len(df)*100:.1f}%)")

avg_missing_per_client = df.isnull().sum(axis=1).mean()
print(f"📊 Среднее количество пропусков на клиента: {avg_missing_per_client:.2f}")

# Распределение количества пропусков по клиентам
missing_distribution = df.isnull().sum(axis=1).value_counts().sort_index()
print("\n📈 Распределение клиентов по количеству пропусков:")
for n_missing, count in missing_distribution.items():
    print(f"   {n_missing} пропусков: {count} клиентов ({count/len(df)*100:.1f}%)")

# =============================================================================
# 4. АНАЛИЗ ЦЕЛЕВОЙ ПЕРЕМЕННОЙ (gorod_client_flg)
# =============================================================================

print("\n" + "=" * 80)
print("4. АНАЛИЗ ЦЕЛЕВОЙ ПЕРЕМЕННОЙ (gorod_client_flg)")
print("=" * 80)

# Создаем маску для фильтрации (экономим память)
city_mask = df['gorod_client_flg'] == 1

city_users = df['gorod_client_flg'].value_counts()
city_users_pct = df['gorod_client_flg'].value_counts(normalize=True) * 100

print(f"\n✅ Количество клиентов Города: {city_users.get(1, 0)} ({city_users_pct.get(1, 0):.1f}%)")
print(f"❌ Количество НЕ-клиентов Города: {city_users.get(0, 0)} ({city_users_pct.get(0, 0):.1f}%)")

print(f"\n📊 Всего клиентов в анализе: {len(df)}")
print(f"   Из них клиентов Города: {city_users.get(1, 0)}")
print(f"   Из них НЕ-клиентов: {city_users.get(0, 0)}")

# =============================================================================
# 5. АНАЛИЗ ДЕМОГРАФИЧЕСКИХ ХАРАКТЕРИСТИК
# =============================================================================

print("\n" + "=" * 80)
print("5. ДЕМОГРАФИЧЕСКИЙ АНАЛИЗ")
print("=" * 80)

# 5.1 Пол
print("\n--- 5.1 Распределение по полу ---")

# Используем группировку вместо создания копий датасета
gender_by_city = df.groupby('gorod_client_flg')['gender_cd'].value_counts(normalize=True).unstack() * 100
gender_by_city.index = ['НЕ-клиенты', 'Клиенты Города']
print("\nРаспределение по полу (%):")
print(gender_by_city.round(1))

# 5.2 Возраст
print("\n--- 5.2 Возрастная статистика ---")

age_stats = df.groupby('gorod_client_flg')['age'].describe()
age_stats.index = ['НЕ-клиенты', 'Клиенты Города']
print("\nВозрастная статистика по группам:")
print(age_stats.round(1))

# Распределение по возрасту (для всех клиентов)
print("\n📊 Общее распределение по возрасту:")
print(df['age'].describe().round(1))

# Возрастные группы
df['age_group'] = pd.cut(df['age'],
                          bins=[0, 18, 25, 35, 45, 55, 65, 100],
                          labels=['<18', '18-25', '26-35', '36-45', '46-55', '56-65', '65+'])

age_distribution = df['age_group'].value_counts().sort_index()
print("\n📈 Распределение по возрастным группам:")
for age_group, count in age_distribution.items():
    print(f"   {age_group}: {count} чел. ({count/len(df)*100:.1f}%)")

# 5.3 Регионы
print("\n--- 5.3 Регионы проживания ---")

# Топ-10 регионов среди клиентов Города (с сортировкой по убыванию)
top_regions_city = df[city_mask]['region'].value_counts().head(10)
print("\n🏆 Топ-10 регионов среди клиентов Города:")
for i, (region, count) in enumerate(top_regions_city.items(), 1):
    print(f"   {i}. Регион {region}: {count} чел.")

# Топ-10 регионов среди НЕ-клиентов
top_regions_non = df[~city_mask]['region'].value_counts().head(10)
print("\n🏆 Топ-10 регионов среди НЕ-клиентов:")
for i, (region, count) in enumerate(top_regions_non.items(), 1):
    print(f"   {i}. Регион {region}: {count} чел.")

# 5.4 Дети
print("\n--- 5.4 Наличие детей ---")

children_by_city = df.groupby('gorod_client_flg')['children_cnt'].apply(lambda x: (x > 0).mean() * 100)
children_by_city.index = ['НЕ-клиенты', 'Клиенты Города']

print("\nДоля клиентов с детьми (%):")
for group, pct in children_by_city.items():
    print(f"   {group}: {pct:.1f}%")

# Общая статистика по детям
print(f"\n📊 Общая статистика по детям:")
print(f"   Всего клиентов с детьми: {(df['children_cnt'] > 0).sum()} чел. ({(df['children_cnt'] > 0).mean()*100:.1f}%)")
print(f"   Среднее количество детей: {df['children_cnt'].mean():.2f}")

# =============================================================================
# 6. АНАЛИЗ СКЛОННОСТЕЙ (ML-СКОРЫ)
# =============================================================================

print("\n" + "=" * 80)
print("6. АНАЛИЗ СКЛОННОСТЕЙ (ML-СКОРЫ)")
print("=" * 80)

score_columns = ['winter_sports_score', 'foot_basket_volleyball_score', 'gym_score',
                 'other_sport_score', 'no_sport_score', 'books_score',
                 'no_pet_score', 'personal_auto_score']

# Рассчитываем средние значения по группам
scores_comparison = df.groupby('gorod_client_flg')[score_columns].mean().T
scores_comparison.columns = ['НЕ-клиенты', 'Клиенты Города']
scores_comparison['Разница'] = scores_comparison['Клиенты Города'] - scores_comparison['НЕ-клиенты']

print("\n📊 Сравнение средних значений склонностей (ML-скоров):")
print(scores_comparison.round(3))

# Находим наибольшие различия
max_diff_col = scores_comparison['Разница'].abs().idxmax()
max_diff_value = scores_comparison.loc[max_diff_col, 'Разница']
print(f"\n🔍 Наибольшая разница наблюдается в склонности к: {max_diff_col}")
print(f"   Разница: {max_diff_value:.3f}")

# =============================================================================
# 7. АНАЛИЗ ИСПОЛЬЗОВАНИЯ ОСНОВНЫХ СЕРВИСОВ
# =============================================================================

print("\n" + "=" * 80)
print("7. АНАЛИЗ ИСПОЛЬЗОВАНИЯ ОСНОВНЫХ СЕРВИСОВ")
print("=" * 80)

main_services = ['fuel', 'supermarket', 'afisha']
service_names = {'fuel': 'Топливо', 'supermarket': 'Продукты', 'afisha': 'Афиша'}

for service in main_services:
    gmv_col = f'{service}_gmv'
    orders_col = f'{service}_n_orders'

    print(f"\n--- {service_names[service]} ---")

    # Процент пользователей
    usage_by_group = df.groupby('gorod_client_flg')[gmv_col].apply(lambda x: (x > 0).mean() * 100)
    usage_by_group.index = ['НЕ-клиенты', 'Клиенты Города']

    print(f"📊 Используют сервис:")
    for group, pct in usage_by_group.items():
        print(f"   {group}: {pct:.1f}%")

    # Средние показатели среди пользователей
    for group_value, group_name in [(0, 'НЕ-клиенты'), (1, 'Клиенты Города')]:
        users = df[(df['gorod_client_flg'] == group_value) & (df[gmv_col] > 0)]
        if len(users) > 0:
            print(f"\n   💰 {group_name} (среди пользователей):")
            print(f"      Средний оборот: {users[gmv_col].mean():.2f}")
            if orders_col in df.columns:
                print(f"      Среднее кол-во заказов: {users[orders_col].mean():.1f}")

# =============================================================================
# 8. АНАЛИЗ ТРАНЗАКЦИЙ ПО КАТЕГОРИЯМ
# =============================================================================

print("\n" + "=" * 80)
print("8. АНАЛИЗ ТРАНЗАКЦИЙ ПО КАТЕГОРИЯМ")
print("=" * 80)

# Собираем все категории транзакций
transaction_cols = [col for col in df.columns if '_gmv' in col
                    and col not in ['fuel_gmv', 'supermarket_gmv', 'afisha_gmv']]

category_summary = []
for col in transaction_cols:
    category = col.replace('_gmv', '')

    # Процент клиентов с транзакциями в каждой группе
    pct_city = (df[city_mask][col] > 0).mean() * 100
    pct_non = (df[~city_mask][col] > 0).mean() * 100

    category_summary.append({
        'Категория': category,
        'Охват_Город_%': round(pct_city, 1),
        'Охват_НЕ-Город_%': round(pct_non, 1),
        'Разница_охвата': round(pct_city - pct_non, 1)
    })

category_df = pd.DataFrame(category_summary)
category_df = category_df.sort_values('Разница_охвата', ascending=False)

print("\n📊 Топ-10 категорий, где клиенты Города активнее всего:")
print(category_df.head(10).to_string(index=False))

print("\n📊 Топ-10 категорий, где клиенты Города наименее активны:")
print(category_df.tail(10).to_string(index=False))

# =============================================================================
# 9. АНАЛИЗ ДОЛЖНОСТЕЙ
# =============================================================================

print("\n" + "=" * 80)
print("9. АНАЛИЗ ДОЛЖНОСТЕЙ")
print("=" * 80)

# Топ-10 должностей среди клиентов Города
top_jobs_city = df[city_mask]['job_title'].value_counts().head(10)
print("\n👔 Топ-10 должностей среди клиентов Города:")
for i, (job, count) in enumerate(top_jobs_city.items(), 1):
    print(f"   {i}. {job}: {count} чел.")

# Топ-10 должностей среди НЕ-клиентов
top_jobs_non = df[~city_mask]['job_title'].value_counts().head(10)
print("\n👔 Топ-10 должностей среди НЕ-клиентов:")
for i, (job, count) in enumerate(top_jobs_non.items(), 1):
    print(f"   {i}. {job}: {count} чел.")

# =============================================================================
# 10. СВОДНАЯ СТАТИСТИКА
# =============================================================================

print("\n" + "=" * 80)
print("10. СВОДНАЯ СТАТИСТИКА")
print("=" * 80)

def calculate_metrics(group, name):
    """Рассчитывает ключевые метрики для группы клиентов"""
    return pd.Series({
        'Группа': name,
        'Кол-во': len(group),
        'Средний возраст': group['age'].mean(),
        'Доля с детьми %': (group['children_cnt'] > 0).mean() * 100,
        'auto_score': group['personal_auto_score'].mean(),
        'sport_score': group[['winter_sports_score', 'foot_basket_volleyball_score',
                               'gym_score', 'other_sport_score']].mean(axis=1).mean(),
        'books_score': group['books_score'].mean(),
        'no_pet_score': group['no_pet_score'].mean(),
        'fuel_users_%': (group['fuel_gmv'] > 0).mean() * 100,
        'supermarket_users_%': (group['supermarket_gmv'] > 0).mean() * 100,
        'afisha_users_%': (group['afisha_gmv'] > 0).mean() * 100
    }).round(2)

summary = pd.DataFrame([
    calculate_metrics(df[city_mask], 'Клиенты Города'),
    calculate_metrics(df[~city_mask], 'НЕ-клиенты')
])

print("\n📊 Сводная статистика по группам:")
print(summary.T)

# =============================================================================
# 11. КОРРЕЛЯЦИОННЫЙ АНАЛИЗ
# =============================================================================

print("\n" + "=" * 80)
print("11. КОРРЕЛЯЦИОННЫЙ АНАЛИЗ")
print("=" * 80)

# Выбираем числовые колонки для корреляции
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if 'party_rk' in numeric_cols:
    numeric_cols.remove('party_rk')
if 'gorod_client_flg' in numeric_cols:
    numeric_cols.remove('gorod_client_flg')  # убираем целевую переменную

correlations = df[numeric_cols].corrwith(df['gorod_client_flg']).sort_values(ascending=False)

print("\n📈 Топ-15 факторов, наиболее коррелирующих с использованием Города:")
for i, (col, corr) in enumerate(correlations.head(15).items(), 1):
    print(f"   {i}. {col}: {corr:.3f}")

print("\n📉 Топ-15 факторов, наименее коррелирующих с использованием Города:")
for i, (col, corr) in enumerate(correlations.tail(15).items(), 1):
    print(f"   {i}. {col}: {corr:.3f}")

# =============================================================================
# 12. ОСНОВНЫЕ ВЫВОДЫ
# =============================================================================

print("\n" + "=" * 80)
print("12. ОСНОВНЫЕ ВЫВОДЫ")
print("=" * 80)

print(f"""
📊 ИТОГИ АНАЛИЗА:

1. РАЗМЕР ДАННЫХ:
   - Всего записей: {len(df)}
   - Дубликатов: {full_duplicates}
   - Клиентов с пропусками: {clients_with_missing} ({clients_with_missing/len(df)*100:.1f}%)

2. ЦЕЛЕВАЯ ПЕРЕМЕННАЯ:
   - Клиентов Города: {city_users.get(1, 0)} ({city_users_pct.get(1, 0):.1f}%)
   - НЕ-клиентов: {city_users.get(0, 0)} ({city_users_pct.get(0, 0):.1f}%)

3. ДЕМОГРАФИЯ:
   - Средний возраст клиентов Города: {df[city_mask]['age'].mean():.1f} лет
   - Средний возраст НЕ-клиентов: {df[~city_mask]['age'].mean():.1f} лет
   - Доля с детьми среди клиентов Города: {(df[city_mask]['children_cnt'] > 0).mean()*100:.1f}%
   - Доля с детьми среди НЕ-клиентов: {(df[~city_mask]['children_cnt'] > 0).mean()*100:.1f}%

4. КЛЮЧЕВЫЕ РАЗЛИЧИЯ:
   - Наибольшая разница в ML-скорах: {max_diff_col} ({max_diff_value:.3f})
   - Самая популярная категория среди клиентов Города: {category_df.iloc[0]['Категория']}
     (охват {category_df.iloc[0]['Охват_Город_%']}% vs {category_df.iloc[0]['Охват_НЕ-Город_%']}%)

5. ИСПОЛЬЗОВАНИЕ ОСНОВНЫХ СЕРВИСОВ:
   - Топливо: клиенты Города {usage_by_group.loc[1] if 'usage_by_group' in locals() else '?'}%
   - Продукты: клиенты Города {usage_by_group.loc[1] if 'usage_by_group' in locals() else '?'}%
   - Афиша: клиенты Города {usage_by_group.loc[1] if 'usage_by_group' in locals() else '?'}%
""")

print("\n" + "=" * 80)
print("✅ АНАЛИЗ ЗАВЕРШЕН")
print("=" * 80)
