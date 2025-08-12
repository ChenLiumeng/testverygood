import pandas as pd
import matplotlib.pyplot as plt
import cntext as ct
import os

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def plot_couplet_length(shanglian, xialian):
    plt.figure(figsize=(10, 6))
    plt.bar(shanglian.index - 0.2, shanglian.values, width=0.4, label='上联', alpha=0.7)
    plt.bar(xialian.index + 0.2, xialian.values, width=0.4, label='下联', alpha=0.7)
    plt.xlabel('字数')
    plt.ylabel('数量')
    plt.title('对联上下联字数分布')
    plt.legend()
    plt.tight_layout()
    plt.show()

def sentiment_analysis(group):
    """对联数据情感分析函数"""
    diction = ct.load_pkl_dict('DUTIR.pkl')['DUTIR']
    text = '；'.join([f"{row['上联']}，{row['下联']}" for _, row in group.iterrows()])
    result = ct.sentiment(text=text, diction=diction, lang='chinese')
    return pd.Series(result)


def main():
    """主函数，仅在直接运行时执行"""
    # 查找对联数据文件
    data_file = None
    for possible_path in [
        '../data/中国对联_demo.csv',
        'data/中国对联_demo.csv',
        '中国对联_demo.csv'
    ]:
        if os.path.exists(possible_path):
            data_file = possible_path
            break
    
    if data_file is None:
        print("未找到对联数据文件")
        return
    
    data = pd.read_csv(data_file)
    
    shanglian_len = data['上联'].astype(str).str.len()
    xialian_len = data['下联'].astype(str).str.len()
    
    shanglian_counts = shanglian_len.value_counts().sort_index()
    xialian_counts = xialian_len.value_counts().sort_index()
    
    plot_couplet_length(shanglian_counts, xialian_counts)
    
    data['总字数'] = shanglian_len + xialian_len
    grouped = data.groupby('总字数')
    
    grouped_result = grouped.apply(sentiment_analysis).reset_index()
    print(grouped_result)


if __name__ == "__main__":
    main()