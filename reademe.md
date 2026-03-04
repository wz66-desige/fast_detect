# 处理数据集
cd ./generation_false_ng
python script_main.py

# 找最近邻bank
cd ./cpr_retrieval_module
python color_zhifangtu_bank.py

# 生成residual
cd ./script
python step1_generate_residual.py

# 训练脚本
cd ./script
python step2_train.py

# 测试脚本
cd ./script
python test.py