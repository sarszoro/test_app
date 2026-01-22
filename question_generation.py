import os
import re
import time
import requests
from openai import OpenAI
import dashscope
from dashscope import Generation
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from readData import *


# Qwen qwen3-max大模型
class QwenQuestionGenerator:
    """Qwen问题生成器"""

    def __init__(self, api_key: Optional[str] = None):
        """
        初始化

        Args:
            api_key: DashScope API密钥
        """
        api_key = api_key or os.getenv("DASHSCOPE_API_KEY")
        if not api_key:
            raise ValueError("请设置DASHSCOPE_API_KEY环境变量")

        dashscope.api_key = api_key
        # self.model = "qwen2.5-72b-instruct"
        self.model = "qwen3-max"

    def generate_question(self, text: str, max_tokens: int = 150) -> str:
        """
        为文本生成相关问题

        Args:
            text: 输入文本
            max_tokens: 最大token数

        Returns:
            生成的问题
        """
        # 构建提示词
        prompt = f"""请基于以下文本内容，生成一个最相关、最有价值的问题：
        
        文本内容：
        {text[:3000]}  # 限制文本长度，避免超过模型限制
        
        要求：
        1. 问题应该聚焦文本的核心内容
        2. 问题应该简洁明了，易于理解
        3. 如果文本包含多个主题，选择最重要的一个生成问题
        4. 只返回问题本身，不要添加任何解释
        
        生成的问题："""

        try:
            response = Generation.call(
                model=self.model,
                prompt=prompt,
                temperature=0.3,
                max_tokens=max_tokens,
                top_p=0.8,
                result_format='message'
            )

            if response.status_code == 200:
                question = response.output.choices[0].message.content.strip()
                # 清理响应，确保只返回问题
                question = question.split('问题：')[-1].strip()
                question = question.split('\n')[0].strip()
                return question
            else:
                print(f"API调用失败: {response.code} - {response.message}")
                return "未能生成问题"

        except Exception as e:
            print(f"生成问题时发生错误: {e}")
            return "生成问题失败"

    def generate_questions_batch(self, slices: List[Dict]) -> List[Dict]:
        """
        批量生成问题

        Args:
            slices: 文本切片列表

        Returns:
            添加了问题的切片列表
        """
        results = []

        for i, slice_data in enumerate(slices):
            print(f"处理切片 {i + 1}/{len(slices)}...")

            # 生成问题
            question = self.generate_question(slice_data['text'])

            # 添加到结果
            result = slice_data.copy()
            result['question'] = question
            results.append(result)

            # 避免API调用过于频繁
            import time
            if i < len(slices) - 1:
                time.sleep(0.5)  # 半秒间隔

        return results


# DeepSeek DeepSeek-V3.2大模型
class DeepSeekQuestionGenerator:
    """DeepSeek问题生成器"""

    def __init__(self, api_key: Optional[str] = None):
        """
        初始化

        Args:
            api_key: DeepSeek API密钥
        """
        api_key = api_key or os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            raise ValueError("请设置DEEPSEEK_API_KEY环境变量")

        # 创建OpenAI客户端，指向DeepSeek API
        self.client = OpenAI(
            api_key=api_key,
            base_url="https://api.deepseek.com"
        )
        self.model = "deepseek-chat"  # 使用DeepSeek-V3.2模型

    def generate_question(self, text: str, max_tokens: int = 150) -> str:
        """
        为文本生成相关问题

        Args:
            text: 输入文本
            max_tokens: 最大token数

        Returns:
            生成的问题
        """
        # 构建提示词
        prompt = f"""请基于以下文本内容，生成一个最相关、最有价值的问题：
        
        文本内容：
        {text[:3000]}  # 限制文本长度，避免超过模型限制
        
        要求：
        1. 问题应该聚焦文本的核心内容
        2. 问题应该简洁明了，易于理解
        3. 如果文本包含多个主题，选择最重要的一个生成问题
        4. 只返回问题本身，不要添加任何解释
        
        生成的问题："""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "你是一个专业的问题生成助手。"},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,
                max_tokens=max_tokens,
                stream=False
            )

            question = response.choices[0].message.content.strip()
            # 清理响应，确保只返回问题
            question = question.split('问题：')[-1].strip()
            question = question.split('\n')[0].strip()
            return question

        except Exception as e:
            print(f"生成问题时发生错误: {e}")
            return "生成问题失败"

    def generate_questions_batch(self, slices: List[Dict]) -> List[Dict]:
        """
        批量生成问题

        Args:
            slices: 文本切片列表

        Returns:
            添加了问题的切片列表
        """
        results = []

        for i, slice_data in enumerate(slices):
            print(f"处理切片 {i + 1}/{len(slices)}...")

            # 生成问题
            question = self.generate_question(slice_data['text'])

            # 添加到结果
            result = slice_data.copy()
            result['question'] = question
            results.append(result)

            # 避免API调用过于频繁
            import time
            if i < len(slices) - 1:
                time.sleep(0.5)  # 半秒间隔

        return results


#豆包 Doubao-Seed-1.6大模型
class DoubaoQuestionGenerator:
    """豆包 Doubao-Seed-1.6 问题生成器"""

    def __init__(self, api_key: Optional[str] = None):
        """
        初始化豆包API客户端

        Args:
            api_key: 豆包API密钥，可从火山引擎控制台获取
        """
        # 1. 修改环境变量名称
        api_key = api_key or os.getenv("DOUBAO_API_KEY")
        if not api_key:
            raise ValueError("请设置 DOUBAO_API_KEY 环境变量")

        # 2. 移除OpenAI客户端，改用requests
        self.api_key = api_key
        # 3. 使用豆包API端点（火山引擎方舟）
        self.api_url = "https://ark.cn-beijing.volces.com/api/v3/chat/completions"
        self.model = "Doubao-Seed-1.6"  # 或从火山引擎获取的具体模型ID

    def generate_question(self, text: str, max_tokens: int = 150) -> str:
        """
        为文本生成相关问题

        Args:
            text: 输入文本
            max_tokens: 最大token数

        Returns:
            生成的问题
        """
        # 提示词保持不变
        prompt = f"""请基于以下文本内容，生成一个最相关、最有价值的问题：

        文本内容：
        {text[:3000]}  # 限制文本长度

        要求：
        1. 问题应该聚焦文本的核心内容
        2. 问题应该简洁明了，易于理解
        3. 如果文本包含多个主题，选择最重要的一个生成问题
        4. 只返回问题本身，不要添加任何解释

        生成的问题："""

        try:
            # 4. 构建豆包API请求
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }

            payload = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": "你是一个专业的问题生成助手。"},
                    {"role": "user", "content": prompt}
                ],
                "temperature": 0.3,
                "max_tokens": max_tokens,
                "stream": False
            }

            # 5. 发送POST请求
            response = requests.post(
                self.api_url,
                headers=headers,
                json=payload,
                timeout=30
            )

            # 6. 检查响应状态
            if response.status_code == 200:
                result = response.json()
                # 7. 解析豆包API响应格式
                question = result["choices"][0]["message"]["content"].strip()

                # 清理响应（与之前相同）
                question = question.split('问题：')[-1].strip()
                question = question.split('\n')[0].strip()
                return question
            else:
                print(f"API调用失败: {response.status_code}")
                print(f"错误信息: {response.text}")
                return "API调用失败"

        except Exception as e:
            print(f"生成问题时发生错误: {e}")
            return "生成问题失败"

    def generate_questions_batch(self, slices: List[Dict]) -> List[Dict]:
        """
        批量生成问题（方法保持不变，但会调用新的generate_question）

        Args:
            slices: 文本切片列表

        Returns:
            添加了问题的切片列表
        """
        results = []

        for i, slice_data in enumerate(slices):
            print(f"处理切片 {i + 1}/{len(slices)}...")

            # 调用新的generate_question方法
            question = self.generate_question(slice_data['text'])

            # 添加到结果
            result = slice_data.copy()
            result['question'] = question
            results.append(result)

            # 避免API调用过于频繁（可根据豆包API限制调整）
            if i < len(slices) - 1:
                time.sleep(0.5)  # 半秒间隔

        return results


class FileProcessor:
    """文件处理器"""

    def __init__(self, api_key: Optional[str] = None):
        self.doc_processor = DocumentProcessor()
        self.question_generator = QwenQuestionGenerator(api_key)

    def process_directory(self, directory_path: str, output_file: str = "questions.xlsx") -> pd.DataFrame:
        """
        处理目录下的所有文档文件

        Args:
            directory_path: 目录路径
            output_file: 输出文件路径

        Returns:
            包含结果的DataFrame
        """
        # 获取所有支持的文件
        files = []
        for ext in self.doc_processor.supported_extensions:
            files.extend(Path(directory_path).glob(f"**/*{ext}"))

        if not files:
            print(f"在目录 {directory_path} 中未找到支持的文件")
            return pd.DataFrame()

        print(f"找到 {len(files)} 个文件:")
        for f in files:
            print(f"  - {f.name}")

        # 处理每个文件
        all_results = []

        for file_path in files:
            print(f"\n处理文件: {file_path.name}")

            try:
                # 提取页面
                pages = self.doc_processor.extract_text_by_pages(str(file_path))

                if not pages:
                    print(f"  警告: 无法从 {file_path.name} 提取文本")
                    continue

                print(f"  提取到 {len(pages)} 页")

                # 按两页切片
                slices = self.doc_processor.slice_by_pages(pages)
                print(f"  生成 {len(slices)} 个切片")

                # 为每个切片生成问题
                slices_with_questions = self.question_generator.generate_questions_batch(slices)

                # 整理结果
                for slice_data in slices_with_questions:
                    all_results.append({
                        '文件名': file_path.name,
                        '文件路径': str(file_path),
                        '切片序号': slice_data['slice_index'],
                        '起始页码': slice_data['start_page'],
                        '结束页码': slice_data['end_page'],
                        '页码范围': f"{slice_data['start_page']}-{slice_data['end_page']}",
                        '问题': slice_data['question'],
                        '文本预览': slice_data['text'][:100] + "..." if len(slice_data['text']) > 100 else slice_data[
                            'text'],
                        '处理时间': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    })

                print(f"  完成，生成 {len(slices_with_questions)} 个问题")

            except Exception as e:
                print(f"  处理文件 {file_path.name} 时出错: {e}")
                import traceback
                traceback.print_exc()

        # 创建DataFrame
        df = pd.DataFrame(all_results)

        # 重新排序列
        columns_order = ['文件名', '切片序号', '页码范围', '起始页码', '结束页码', '问题',
                         '文本预览', '文件路径', '处理时间']
        df = df[[col for col in columns_order if col in df.columns]]

        # 保存到文件
        if output_file.endswith('.xlsx'):
            df.to_excel(output_file, index=False, engine='openpyxl')
        elif output_file.endswith('.csv'):
            df.to_csv(output_file, index=False, encoding='utf-8-sig')
        else:
            # 默认保存为Excel
            output_file = output_file.rsplit('.', 1)[0] + '.xlsx'
            df.to_excel(output_file, index=False, engine='openpyxl')

        print(f"\n处理完成！结果已保存到: {output_file}")
        print(f"总共处理了 {len(files)} 个文件，生成了 {len(df)} 个问题")

        return df

    def process_single_file(self, file_path: str, output_file: Optional[str] = None) -> pd.DataFrame:
        """
        处理单个文件

        Args:
            file_path: 文件路径
            output_file: 输出文件路径

        Returns:
            包含结果的DataFrame
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在: {file_path}")

        # 提取扩展名
        ext = os.path.splitext(file_path)[1].lower()
        if ext not in self.doc_processor.supported_extensions:
            raise ValueError(f"不支持的文件格式: {ext}")

        print(f"处理文件: {file_path}")

        # 提取页面
        pages = self.doc_processor.extract_text_by_pages(file_path)

        if not pages:
            print("警告: 无法提取文本")
            return pd.DataFrame()

        print(f"提取到 {len(pages)} 页")

        # 按两页切片
        slices = self.doc_processor.slice_by_pages(pages)
        print(f"生成 {len(slices)} 个切片")

        # 为每个切片生成问题
        slices_with_questions = self.question_generator.generate_questions_batch(slices)

        # 整理结果
        all_results = []
        for slice_data in slices_with_questions:
            all_results.append({
                '文件名': os.path.basename(file_path),
                '文件路径': file_path,
                '切片序号': slice_data['slice_index'],
                '起始页码': slice_data['start_page'],
                '结束页码': slice_data['end_page'],
                '页码范围': f"{slice_data['start_page']}-{slice_data['end_page']}",
                '问题': slice_data['question'],
                '文本预览': slice_data['text'][:100] + "..." if len(slice_data['text']) > 100 else slice_data['text'],
                '处理时间': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            })

        # 创建DataFrame
        df = pd.DataFrame(all_results)

        # 重新排序列
        columns_order = ['文件名', '切片序号', '页码范围', '起始页码', '结束页码', '问题',
                         '文本预览', '文件路径', '处理时间']
        df = df[[col for col in columns_order if col in df.columns]]

        # 保存到文件
        if output_file:
            if output_file.endswith('.xlsx'):
                df.to_excel(output_file, index=False, engine='openpyxl')
            elif output_file.endswith('.csv'):
                df.to_csv(output_file, index=False, encoding='utf-8-sig')
            print(f"结果已保存到: {output_file}")

        print(f"处理完成！生成了 {len(df)} 个问题")

        return df


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description="从文档中提取问题")
    parser.add_argument("--input", "-i", required=True, help="输入文件或目录路径")
    parser.add_argument("--output", "-o", default="questions.xlsx", help="输出文件路径")
    parser.add_argument("--api_key", "-k", help="DashScope API密钥（可选，优先使用环境变量）")

    args = parser.parse_args()

    # 设置API密钥
    api_key = args.api_key or os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        print("错误: 请提供API密钥或设置DASHSCOPE_API_KEY环境变量")
        print("您可以在阿里云控制台获取API密钥: https://dashscope.console.aliyun.com/")
        return

    # 创建处理器
    processor = FileProcessor(api_key)

    # 检查输入路径
    input_path = args.input
    if os.path.isfile(input_path):
        # 处理单个文件
        df = processor.process_single_file(input_path, args.output)
    elif os.path.isdir(input_path):
        # 处理目录
        df = processor.process_directory(input_path, args.output)
    else:
        print(f"错误: 路径不存在 {input_path}")
        return

    # 显示结果预览
    if not df.empty:
        print("\n结果预览:")
        print("=" * 80)
        print(df[['文件名', '切片序号', '页码范围', '问题']].head())
        print("=" * 80)

        # 保存预览到文本文件
        preview_file = args.output.rsplit('.', 1)[0] + '_preview.txt'
        with open(preview_file, 'w', encoding='utf-8') as f:
            f.write("问题提取结果预览\n")
            f.write("=" * 80 + "\n")
            for _, row in df.iterrows():
                f.write(f"\n文件名: {row['文件名']}\n")
                f.write(f"页码范围: {row['页码范围']}\n")
                f.write(f"问题: {row['问题']}\n")
                f.write("-" * 40 + "\n")
        print(f"详细预览已保存到: {preview_file}")


# 交互式使用示例
def interactive_example():
    """交互式示例"""
    print("文档问题提取工具")
    print("=" * 50)

    # 获取API密钥
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        api_key = input("请输入DashScope API密钥: ").strip()

    # 创建处理器
    processor = FileProcessor(api_key)

    # 选择处理模式
    print("\n请选择处理模式:")
    print("1. 处理单个文件")
    print("2. 处理整个目录")
    choice = input("请输入选项 (1/2): ").strip()

    if choice == '1':
        file_path = input("请输入文件路径: ").strip()
        output_file = input("请输入输出文件路径 (默认为 questions.xlsx): ").strip()
        if not output_file:
            output_file = "questions.xlsx"

        df = processor.process_single_file(file_path, output_file)

    elif choice == '2':
        dir_path = input("请输入目录路径: ").strip()
        output_file = input("请输入输出文件路径 (默认为 questions.xlsx): ").strip()
        if not output_file:
            output_file = "questions.xlsx"

        df = processor.process_directory(dir_path, output_file)

    else:
        print("无效选项")
        return

    if not df.empty:
        print("\n处理完成！前5条结果:")
        print(df[['文件名', '页码范围', '问题']].head())

        # 导出选项
        export_choice = input("\n是否将结果导出为JSON格式? (y/n): ").strip().lower()
        if export_choice == 'y':
            json_file = output_file.rsplit('.', 1)[0] + '.json'
            df.to_json(json_file, orient='records', force_ascii=False, indent=2)
            print(f"JSON格式结果已保存到: {json_file}")


if __name__ == "__main__":
    # 使用方式1: 命令行参数
    # python script.py --input /path/to/documents --output output.xlsx

    # 使用方式2: 交互式
    # interactive_example()

    # 使用方式3: 直接代码调用
    # api_key = os.getenv("DASHSCOPE_API_KEY")
    # qwen api_key
    api_key = "sk-79453729a2ca4b87a48ff01b52b3b606"
    # deepseek api_key
    # doubao api_key

    if api_key:
        processor = FileProcessor(api_key)

        # 处理单个文件
        # df = processor.process_single_file("example.pdf", "output.xlsx")

        # 处理整个目录
        df = processor.process_directory("D:\\work\\黄石税务\\国税政策\\test", "output_qwen3_max.xlsx")

        print("请取消注释上面的代码并设置文件路径")
    else:
        print("请设置DASHSCOPE_API_KEY环境变量")