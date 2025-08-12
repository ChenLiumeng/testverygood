# 降水数据分析项目

这是一个用于分析降水数据的 Python 项目，主要功能包括降水数据的读取、统计分析、可视化以及时空变化趋势分析。

## 项目特性

- 🌧️ **降水数据分析**: 支持多种格式的降水数据读取和分析
- 📊 **统计分析**: 提供详细的降水统计指标和趋势分析
- 📈 **数据可视化**: 生成专业的降水分析图表和地图
- 🗂️ **数据处理**: 支持 NetCDF、TIFF 等多种地理数据格式
- 📄 **文本分析**: 集成 cntext 文本分析工具
- 📝 **对联分析**: 支持中文对联数据的处理和分析

## 安装环境

### 1. 克隆项目
```bash
git clone <your-repository-url>
cd testverygood
```

### 2. 创建虚拟环境
```bash
python3 -m venv venv
```

### 3. 激活虚拟环境

#### 方式一：使用激活脚本（推荐）
```bash
./activate_env.sh
```

#### 方式二：手动激活
```bash
# macOS/Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 4. 安装依赖
```bash
pip install --upgrade pip
pip install -r requirements.txt

# 可选：安装开发环境依赖
pip install -r dev_requirements.txt
```

## 项目结构

```
testverygood/
├── venv/                          # 虚拟环境
├── cntext-main/                   # 中文文本分析工具
│   ├── cntext/                    # 核心模块
│   ├── docs/                      # 文档
│   └── examples/                  # 示例代码
├── precipitation_analysis.py      # 主要分析脚本
├── precipitation.nc               # 降水数据文件
├── read_couplet_csv.py           # 对联数据读取脚本
├── test_read_couplet_csv.py      # 测试文件
├── 中国对联_demo.csv               # 对联示例数据
├── 2013_irr_lands.tif            # 2013年灌溉土地数据
├── requirements.txt               # 项目依赖
├── requirements_frozen.txt        # 精确版本依赖
├── dev_requirements.txt           # 开发环境依赖
├── activate_env.sh               # 虚拟环境激活脚本
├── .gitignore                    # Git忽略文件配置
└── README.md                      # 项目说明文档
```

## 使用方法

### 降水数据分析

运行主要的降水分析脚本：

```bash
python precipitation_analysis.py
```

该脚本将执行以下分析：
- 降水数据加载和预处理
- 基础统计分析
- 时间序列分析
- 空间分布分析
- 季节性变化分析
- 趋势分析和可视化

### 对联数据分析

```bash
python read_couplet_csv.py
```

### 运行测试

```bash
python test_read_couplet_csv.py
```

## 主要功能模块

### 1. 降水数据分析 (`precipitation_analysis.py`)

- **数据加载**: 支持 NetCDF 格式的降水数据
- **统计分析**: 计算降水的基本统计指标
- **时间分析**: 分析降水的时间变化趋势
- **空间分析**: 分析降水的空间分布特征
- **可视化**: 生成各种分析图表

### 2. 文本分析工具 (`cntext-main/`)

集成了强大的中文文本分析工具，支持：
- 情感分析
- 词频统计
- 语义相似度计算
- 词向量分析

### 3. 对联数据处理

- CSV 格式对联数据的读取和处理
- 对联文本的分析和统计

## 依赖库

主要依赖包括：

- `xarray` - 多维数组数据处理
- `matplotlib` - 数据可视化
- `numpy` - 数值计算
- `pandas` - 数据分析
- `netCDF4` - NetCDF 文件处理
- `scipy` - 科学计算
- `seaborn` - 统计数据可视化
- `rasterio` - 地理栅格数据处理
- `geopandas` - 地理数据分析
- `cartopy` - 地图制作

## 输出文件

运行分析后会生成以下输出文件：

- `precipitation_analysis.png` - 降水分析图表
- `precipitation_analysis_detailed.png` - 详细分析图表
- `summer_precipitation_analysis.png` - 夏季降水分析

## 贡献

欢迎提交 Issue 和 Pull Request 来改进这个项目。

## 许可证

本项目采用 MIT 许可证。

## 联系方式

如有问题，请通过以下方式联系：
- Email: [您的邮箱]
- GitHub: [您的GitHub用户名]

---

**注意**: 确保在运行脚本前已正确安装所有依赖并激活虚拟环境。
