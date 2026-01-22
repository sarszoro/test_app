import os
from typing import Optional, Dict, Any
from openai import OpenAI
import dashscope
from dashscope import Generation
import json


class DeepSeekQuestionExtractor:
    def __init__(self, api_key: Optional[str] = None):
        """
        初始化DeepSeek API客户端

        Args:
            api_key: DeepSeek API密钥，如果为None则从环境变量读取
        """
        api_key = api_key or os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            raise ValueError("请提供API密钥或设置DEEPSEEK_API_KEY环境变量")

        self.client = OpenAI(
            api_key=api_key,
            base_url="https://api.deepseek.com"  # DeepSeek API端点
        )

    def extract_question_from_text(self, text: str, model: str = "deepseek-chat") -> str:
        """
        从指定文本中提取/生成相关问题

        Args:
            text: 输入文本
            model: 使用的模型名称

        Returns:
            提取/生成的问题字符串
        """
        # 构建提示词
        prompt = f"""请从以下文本中提取或生成一个核心问题。要求：
        1. 如果文本中已经包含明确的问题，直接提取最核心的问题
        2. 如果文本没有直接提问，根据文本内容生成一个最相关、最有价值的问题
        3. 问题应该简洁明了，聚焦文本的核心主题

        文本内容：
        {text}

        请只返回问题本身，不要添加任何解释或额外文本。"""

        try:
            response = self.client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "你是一个专业的问题提取助手，擅长从文本中识别和生成核心问题。"},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,  # 较低的温度使输出更确定
                max_tokens=100,
            )

            question = response.choices[0].message.content.strip()
            return question

        except Exception as e:
            print(f"API调用失败: {e}")
            # 如果API调用失败，使用简单的启发式方法提取问题
            return self._fallback_question_extraction(text)

    def _fallback_question_extraction(self, text: str) -> str:
        """
        后备方法：使用启发式规则提取问题

        Args:
            text: 输入文本

        Returns:
            提取的问题
        """
        # 查找文本中的问句
        import re

        # 匹配常见的中文问题模式
        question_patterns = [
            r'([^。！？；]*[吗呢吧啊]？[？?][^。！？；]*)',
            r'为什么[^。！？；]*[？?]',
            r'如何[^。！？；]*[？?]',
            r'怎样[^。！？；]*[？?]',
            r'什么[^。！？；]*[？?]',
            r'哪个[^。！？；]*[？?]',
            r'哪些[^。！？；]*[？?]',
        ]

        for pattern in question_patterns:
            matches = re.findall(pattern, text)
            if matches:
                # 返回第一个匹配的问题
                return matches[0].strip()

        # 如果没有找到明确的问题，根据文本生成
        sentences = re.split(r'[。！？；]', text)
        if sentences and len(sentences[0]) > 5:
            # 使用第一句作为基础生成问题
            first_sentence = sentences[0].strip()
            if len(first_sentence) > 20:
                first_sentence = first_sentence[:20] + "..."
            return f"关于{first_sentence}的主要问题是什么？"

        return "这段文本的核心内容是什么？"


class QwenQuestionExtractor:
    """使用Qwen 2.5-72B模型提取问题"""

    def __init__(self, api_key: Optional[str] = None):
        """
        初始化Qwen API客户端

        Args:
            api_key: 阿里云DashScope API密钥
        """
        api_key = api_key or os.getenv("DASHSCOPE_API_KEY")
        if not api_key:
            raise ValueError("请提供阿里云DashScope API密钥或设置DASHSCOPE_API_KEY环境变量")

        dashscope.api_key = api_key
        self.model = "qwen2.5-72b-instruct"

    def extract_question(self, text: str, temperature: float = 0.3) -> str:
        """
        从文本中提取问题

        Args:
            text: 输入文本
            temperature: 生成温度

        Returns:
            提取的问题
        """
        # 构建提示词
        prompt = f"""请从以下文本中提取或生成一个核心问题：

        文本内容：
        {text}
        
        要求：
        1. 如果文本中已经有明确问题，直接提取最核心的问题
        2. 如果文本是陈述性内容，根据文本生成一个最相关的问题
        3. 问题应该简洁明了，抓住文本核心
        4. 只返回问题本身，不要添加任何解释
        
        问题："""

        try:
            response = Generation.call(
                model=self.model,
                prompt=prompt,
                temperature=temperature,
                max_tokens=100,
                top_p=0.8,
                result_format='message'  # 返回消息格式
            )

            if response.status_code == 200:
                return response.output.choices[0].message.content.strip()
            else:
                print(f"API调用失败: {response.code} - {response.message}")
                return self._fallback_extraction(text)

        except Exception as e:
            print(f"发生错误: {e}")
            return self._fallback_extraction(text)

    def extract_with_context(self, text: str, context: Optional[str] = None) -> Dict[str, Any]:
        """
        带上下文的问题提取

        Args:
            text: 主要文本
            context: 额外上下文

        Returns:
            提取结果字典
        """
        messages = [
            {"role": "system", "content": "你是一个专业的问题提取助手。"}
        ]

        if context:
            messages.append({
                "role": "user",
                "content": f"上下文：{context}\n\n现在分析以下文本：{text}\n\n请提取或生成一个核心问题："
            })
        else:
            messages.append({
                "role": "user",
                "content": f"请从以下文本中提取或生成一个核心问题：\n\n{text}"
            })

        try:
            response = Generation.call(
                model=self.model,
                messages=messages,
                temperature=0.3,
                max_tokens=150,
                top_p=0.8
            )

            if response.status_code == 200:
                question = response.output.choices[0].message.content.strip()
                return {
                    "success": True,
                    "question": question,
                    "model": self.model,
                    "text_preview": text[:100]
                }
            else:
                return {
                    "success": False,
                    "error": f"{response.code}: {response.message}",
                    "question": self._fallback_extraction(text)
                }

        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "question": self._fallback_extraction(text)
            }

    def batch_extract(self, texts: list, output_file: Optional[str] = None) -> list:
        """
        批量提取问题

        Args:
            texts: 文本列表
            output_file: 输出文件路径

        Returns:
            提取结果列表
        """
        results = []

        for i, text in enumerate(texts):
            print(f"处理第 {i + 1}/{len(texts)} 个文本...")
            question = self.extract_question(text)

            results.append({
                "id": i + 1,
                "text_preview": text[:100] + "..." if len(text) > 100 else text,
                "question": question
            })

        if output_file:
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print(f"结果已保存到: {output_file}")

        return results

    def _fallback_extraction(self, text: str) -> str:
        """后备提取方法"""
        import re
        # 尝试提取文本中的问句
        question_patterns = [
            r'([^。！？；]*[吗呢吧啊]？[？?][^。！？；]*)',
            r'为什么[^。！？；]*[？?]',
            r'如何[^。！？；]*[？?]',
            r'怎样[^。！？；]*[？?]',
            r'什么[^。！？；]*[？?]',
            r'哪个[^。！？；]*[？?]',
            r'哪些[^。！？；]*[？?]',
        ]

        for pattern in question_patterns:
            matches = re.findall(pattern, text)
            if matches:
                return matches[0].strip()

        # 生成一个通用问题
        sentences = re.split(r'[。！？；]', text)
        if sentences and len(sentences[0].strip()) > 10:
            first_sent = sentences[0].strip()
            return f"关于{first_sent[:20]}...的主要问题是什么？"

        return "这段文本的核心问题是什么？"


def main():
    # 使用示例

    # 1. 设置API密钥（推荐通过环境变量设置）
    # export DEEPSEEK_API_KEY="your-api-key-here"

    # 2. 初始化提取器
    # extractor = DeepSeekQuestionExtractor(api_key="1b7c86c5961141a991a289f1a1d291f5qazxse")
    extractor = QwenQuestionExtractor(api_key="sk-79453729a2ca4b87a48ff01b52b3b606")

    # 3. 示例文本
    sample_texts = [
        """
        大语言模型在自然语言处理领域取得了显著进展。这些模型通过海量数据训练，
        能够理解和生成人类语言。然而，模型的可解释性和偏见问题仍然存在挑战。
        研究人员正在探索各种方法来提高模型的透明度和公平性。
        """,

        """
        气候变化导致全球气温上升，极端天气事件增多。减少碳排放是应对气候变化的关键措施，
        但各国在减排责任和资金支持方面存在分歧。国际社会需要加强合作，
        共同制定有效的应对策略。
        """,

        """
        如何优化深度学习模型的训练效率？有哪些常用的优化技巧和方法可以提高训练速度？
        """
    ]

    # # 4. 提取问题
    # for i, text in enumerate(sample_texts, 1):
    #     print(f"\n{'=' * 50}")
    #     print(f"示例 {i}:")
    #     print(f"输入文本: {text[:100]}...")
    #
    #     question = extractor.extract_question_from_text(text)
    #     print(f"提取的问题: {question}")

    # 单个文本提取
    print("=" * 60)
    print("单个文本提取示例:")
    print("=" * 60)

    for i, text in enumerate(sample_texts, 1):
        question = extractor.extract_question(text)
        print(f"\n示例 {i}:")
        print(f"输入文本: {text[:80]}...")
        print(f"提取问题: {question}")

    # 批量提取
    print("\n" + "=" * 60)
    print("批量提取示例:")
    print("=" * 60)

    results = extractor.batch_extract(sample_texts, "qwen_extracted_questions.json")

    for result in results:
        print(f"\nID: {result['id']}")
        print(f"文本预览: {result['text_preview']}")
        print(f"问题: {result['question']}")


    # 5. 批量处理示例
    def batch_extract_questions(texts: list, output_file: Optional[str] = None):
        """
        批量提取问题

        Args:
            texts: 文本列表
            output_file: 输出文件路径（可选）
        """
        results = []
        for idx, text in enumerate(texts):
            question = extractor.extract_question_from_text(text)
            results.append({
                "id": idx + 1,
                "text_preview": text[:50] + "..." if len(text) > 50 else text,
                "extracted_question": question
            })

            print(f"\n文本 {idx + 1}:")
            print(f"  预览: {text[:50]}...")
            print(f"  问题: {question}")

        # 保存结果到文件
        if output_file:
            import json
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print(f"\n结果已保存到: {output_file}")

        return results



if __name__ == "__main__":
    # 运行主函数
    main()
    print("check!")
