from typing import List, Dict, Tuple, Optional
from pathlib import Path
import pandas as pd
import re
import os


"""从docx提取文本"""
try:
    from docx import Document
except ImportError:
    raise ImportError("请安装python-docx: pip install python-docx")

"""从PDF提取文本"""
try:
    import PyPDF2
except ImportError:
    raise ImportError("请安装PyPDF2: pip install PyPDF2")

"""从doc提取文本（旧版Word）"""
try:
    import docx2txt
except ImportError:
    raise ImportError("请安装docx2txt: pip install docx2txt")


class DocumentProcessor:
    """文档处理器，支持doc、docx、pdf文件"""

    def __init__(self):
        self.supported_extensions = ['.pdf', '.docx', '.doc']

    def extract_text_by_pages(self, file_path: str) -> List[Tuple[int, str]]:
        """
        从文件中提取文本，按页返回

        Returns:
            列表，每个元素为(页码, 文本内容)
        """
        ext = os.path.splitext(file_path)[1].lower()

        if ext == '.pdf':
            return self._extract_from_pdf(file_path)
        elif ext == '.docx':
            return self._extract_from_docx(file_path)
        elif ext == '.doc':
            return self._extract_from_doc(file_path)
        else:
            raise ValueError(f"不支持的文件格式: {ext}")

    def _extract_from_pdf(self, file_path: str) -> List[Tuple[int, str]]:
        pages = []
        try:
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)

                for page_num in range(len(pdf_reader.pages)):
                    page = pdf_reader.pages[page_num]
                    text = page.extract_text()
                    # 清理文本
                    text = self._clean_text(text)
                    if text.strip():  # 只添加非空页
                        pages.append((page_num + 1, text))

        except Exception as e:
            print(f"读取PDF文件失败 {file_path}: {e}")
            return []

        return pages

    def _extract_from_docx(self, file_path: str) -> List[Tuple[int, str]]:
        pages = []
        try:
            doc = Document(file_path)

            # docx没有内置的分页信息，我们按段落模拟分页
            # 假设每页大约500个字符
            current_page = 1
            current_text = ""
            char_count = 0

            for para in doc.paragraphs:
                text = para.text.strip()
                if text:
                    current_text += text + "\n"
                    char_count += len(text)

                    # 每500字符左右作为一页
                    if char_count >= 500:
                        if current_text.strip():
                            pages.append((current_page, current_text.strip()))
                            current_page += 1
                            current_text = ""
                            char_count = 0

            # 添加最后一页
            if current_text.strip():
                pages.append((current_page, current_text.strip()))

        except Exception as e:
            print(f"读取docx文件失败 {file_path}: {e}")
            return []

        return pages

    def _extract_from_doc(self, file_path: str) -> List[Tuple[int, str]]:

        pages = []
        try:
            # 使用docx2txt提取全部文本
            full_text = docx2txt.process(file_path)

            if not full_text.strip():
                return []

            # 按段落分割并模拟分页
            paragraphs = [p.strip() for p in full_text.split('\n') if p.strip()]

            current_page = 1
            current_text = ""
            char_count = 0

            for para in paragraphs:
                current_text += para + "\n"
                char_count += len(para)

                # 每500字符左右作为一页
                if char_count >= 500:
                    if current_text.strip():
                        pages.append((current_page, current_text.strip()))
                        current_page += 1
                        current_text = ""
                        char_count = 0

            # 添加最后一页
            if current_text.strip():
                pages.append((current_page, current_text.strip()))

        except Exception as e:
            print(f"读取doc文件失败 {file_path}: {e}")
            # 尝试使用textract
            try:
                import textract
                full_text = textract.process(file_path).decode('utf-8')
                if full_text.strip():
                    pages.append((1, self._clean_text(full_text)))
            except:
                pass

        return pages

    def _clean_text(self, text: str) -> str:
        """清理文本"""
        # 移除多余的空格和换行
        text = re.sub(r'\s+', ' ', text)
        # 移除特殊字符（保留中文、英文、数字和常见标点）
        text = re.sub(
            r'[^\u4e00-\u9fff\u3400-\u4dbfa-zA-Z0-9\s\.\,\!\?\;\\:\-\（\）\《\》\「\」\，\。\！\？\；\：\-\"\'\`\~\@\#\$\%\^\&\*\(\)\_\+\=\[\]\{\}\|\\\<\>]',
            '', text)
        return text.strip()

    def slice_by_pages(self, pages: List[Tuple[int, str]]) -> List[Dict]:
        """
        将页面按每两页切片

        Args:
            pages: 页面列表，格式为[(页码, 文本), ...]

        Returns:
            切片列表，每个元素包含起始页、结束页和合并文本
        """
        slices = []

        # ## 每3页切一片
        # for i in range(0, len(pages), 3):
        #     start_page = pages[i][0]
        #
        #     if i < (len(pages) - 2):
        #         end_page = pages[i + 2][0]
        #         # 合并3页文本
        #         combined_text = pages[i][1] + "\n\n" + pages[i + 1][1] + "\n\n" + pages[i + 2][1]
        #     elif i == (len(pages) - 2):
        #         end_page = pages[i + 1][0]
        #         # 合并2页文本
        #         combined_text = pages[i][1] + "\n\n" + pages[i + 1][1]
        #     else:
        #         end_page = pages[i][0]
        #         combined_text = pages[i][1]
        #
        #     slices.append({
        #         'start_page': start_page,
        #         'end_page': end_page,
        #         'text': combined_text,
        #         'slice_index': len(slices) + 1
        #     })

        ## 每2页切一片
        for i in range(0, len(pages), 2):
            start_page = pages[i][0]

            if i + 1 < len(pages):
                end_page = pages[i + 1][0]
                # 合并两页文本
                combined_text = pages[i][1] + "\n\n" + pages[i + 1][1]
            else:
                end_page = pages[i][0]
                combined_text = pages[i][1]

            slices.append({
                'start_page': start_page,
                'end_page': end_page,
                'text': combined_text,
                'slice_index': len(slices) + 1
            })

        return slices


