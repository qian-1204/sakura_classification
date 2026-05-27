"""
樱花图片爬虫工具 - 增强版
添加了更完善的反爬机制
"""
import os
import requests
from bs4 import BeautifulSoup
import time
import random
import json
from urllib.parse import quote

class SakuraImageCrawler:
    def __init__(self, save_base_dir='./dataset'):
        self.save_base_dir = save_base_dir
        self.session = requests.Session()
        
        # 随机User-Agent列表
        self.user_agents = [
            'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36',
            'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:121.0) Gecko/20100101 Firefox/121.0',
            'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.2 Safari/605.1.15'
        ]
        
        self.class_names = ['染井吉野樱', '关山樱', '寒绯樱', '大岛樱', '阳光樱']
        
    def get_random_headers(self):
        """生成随机请求头"""
        return {
            'User-Agent': random.choice(self.user_agents),
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'zh-CN,zh;q=0.9,en;q=0.8',
            'Accept-Encoding': 'gzip, deflate',
            'Connection': 'keep-alive',
            'Referer': 'https://image.baidu.com/',
            'Cache-Control': 'max-age=0'
        }
    
    def download_image(self, url, save_path):
        """下载单张图片，添加重试机制"""
        max_retries = 3
        
        for retry in range(max_retries):
            try:
                headers = self.get_random_headers()
                response = self.session.get(url, headers=headers, timeout=15)
                
                if response.status_code == 200:
                    with open(save_path, 'wb') as f:
                        f.write(response.content)
                    return True
                elif response.status_code == 403:
                    print(f"  访问被拒绝，等待后重试 ({retry+1}/{max_retries})")
                    time.sleep(random.uniform(5, 10))
                else:
                    print(f"  HTTP错误: {response.status_code}")
                    return False
            except Exception as e:
                print(f"  下载失败 ({retry+1}/{max_retries}): {str(e)[:50]}")
                if retry < max_retries - 1:
                    time.sleep(random.uniform(3, 6))
        
        return False
    
    def crawl_baidu_images(self, keyword, max_count=100):
        """从百度图片搜索下载图片（增强版）"""
        print(f"\n正在搜索: {keyword}")
        
        save_dir = os.path.join(self.save_base_dir, keyword)
        os.makedirs(save_dir, exist_ok=True)
        
        downloaded_count = 0
        page = 0
        
        while downloaded_count < max_count:
            try:
                # 使用带Cookie的请求
                self.session.cookies.clear()
                
                # 先访问主页获取Cookie
                self.session.get('https://image.baidu.com/', headers=self.get_random_headers())
                
                # 构造搜索URL
                encoded_keyword = quote(keyword)
                url = f"https://image.baidu.com/search/acjson?tn=resultjson_com&ipn=rj&word={encoded_keyword}&pn={page * 30}&rn=30&gsm=1e&1600000000000="
                
                headers = self.get_random_headers()
                response = self.session.get(url, headers=headers, timeout=20)
                response.encoding = 'utf-8'
                
                try:
                    data = response.json()
                except json.JSONDecodeError:
                    print("  JSON解析失败，可能被拦截")
                    time.sleep(random.uniform(10, 15))
                    continue
                
                # 检查是否有数据
                if not data.get('data') or len(data['data']) < 2:
                    print("  没有更多图片或被限制")
                    break
                
                for item in data.get('data', []):
                    if downloaded_count >= max_count:
                        break
                    
                    # 尝试获取不同分辨率的图片URL
                    img_url = item.get('largeImageUrl') or item.get('middleURL') or item.get('thumbURL')
                    if not img_url:
                        continue
                    
                    # 生成文件名
                    ext = 'jpg'
                    if '.png' in img_url.lower():
                        ext = 'png'
                    elif '.gif' in img_url.lower():
                        ext = 'gif'
                    
                    filename = f"{keyword}_{downloaded_count + 1}.{ext}"
                    save_path = os.path.join(save_dir, filename)
                    
                    print(f"  [{downloaded_count+1}/{max_count}] 正在下载 {img_url[:50]}...")
                    
                    if self.download_image(img_url, save_path):
                        downloaded_count += 1
                    
                    # 随机延迟，模拟人类行为
                    delay = random.uniform(1.5, 3.5)
                    time.sleep(delay)
                
                page += 1
                
                # 每5页增加延迟
                if page % 5 == 0:
                    print(f"  已翻页 {page} 次，稍作休息...")
                    time.sleep(random.uniform(5, 10))
                
                if page > 15:
                    break
                    
            except Exception as e:
                print(f"  请求失败: {str(e)[:80]}")
                time.sleep(random.uniform(5, 10))
                continue
        
        print(f"  共下载 {downloaded_count} 张图片")
        return downloaded_count
    
    def crawl_all_classes(self, max_count_per_class=100):
        """爬取所有类别的图片"""
        print("="*60)
        print("开始爬取樱花图片数据集")
        print("="*60)
        
        total_count = 0
        for i, class_name in enumerate(self.class_names):
            print(f"\n[{i+1}/{len(self.class_names)}] 处理: {class_name}")
            count = self.crawl_baidu_images(class_name, max_count_per_class)
            total_count += count
            
            # 类别之间增加延迟
            if i < len(self.class_names) - 1:
                print(f"  切换类别，等待 {5} 秒...")
                time.sleep(5)
        
        print("\n" + "="*60)
        print(f"爬取完成！共下载 {total_count} 张图片")
        print("保存位置: " + self.save_base_dir)
        print("="*60)
        
        return total_count

def manual_download_guide():
    """打印手动下载指南"""
    guide = """
╔══════════════════════════════════════════════════════════════╗
║                   手动下载樱花图片指南                        ║
╚══════════════════════════════════════════════════════════════╝

📌 步骤1：打开浏览器访问百度图片
    网址：https://image.baidu.com/

📌 步骤2：搜索各品种樱花
    依次搜索以下关键词：
    1. 染井吉野樱
    2. 关山樱
    3. 寒绯樱
    4. 大岛樱
    5. 阳光樱

📌 步骤3：下载图片
    1. 右键点击图片 → "保存图片为..."
    2. 或者使用浏览器批量下载插件（如Fatkun图片下载）
    3. 每个品种下载100-200张

📌 步骤4：整理到数据集目录
    将图片按以下结构存放：
    dataset/
    ├── 染井吉野樱/
    │   ├── img_001.jpg
    │   ├── img_002.jpg
    │   └── ...
    ├── 关山樱/
    │   └── ...
    ├── 寒绯樱/
    │   └── ...
    ├── 大岛樱/
    │   └── ...
    └── 阳光樱/
        └── ...

📌 步骤5：使用分类工具检查
    python organize_dataset.py --mode interactive --source ./dataset

💡 小贴士：
    • 尽量下载清晰、主体明确的图片
    • 包含不同角度、光照条件的图片
    • 避免下载重复或质量差的图片

"""
    print(guide)

if __name__ == '__main__':
    print("樱花图片爬虫工具 - 增强版")
    print("="*60)
    print("选择操作模式:")
    print("1. 自动爬取（已增强反爬机制）")
    print("2. 查看手动下载指南")
    print("="*60)
    
    try:
        choice = input("请输入选择 (1/2): ").strip()
        
        if choice == '1':
            crawler = SakuraImageCrawler()
            max_count = int(input("每品种下载数量 (默认80): ") or "80")
            crawler.crawl_all_classes(max_count)
        elif choice == '2':
            manual_download_guide()
        else:
            print("无效选择")
            
    except KeyboardInterrupt:
        print("\n用户中断操作")
    except Exception as e:
        print(f"发生错误: {e}")