"""Botanical Knowledge Base for Plant Disease Detection AI.

Provides comprehensive disease information, symptoms, causes, and treatment
recommendations for all 38 classes across 14 crop species in the PlantVillage dataset.
"""

from typing import Any, Dict, Optional

# Comprehensive mapping of class labels to botanical metadata
BOTANICAL_DISEASE_INFO: Dict[str, Dict[str, Any]] = {
    "Apple___Apple_scab": {
        "crop_vi": "Táo (Apple)",
        "disease_vi": "Bệnh vảy táo (Apple Scab)",
        "disease_en": "Apple Scab",
        "is_healthy": False,
        "pathogen": "Nấm Venturia inaequalis",
        "symptoms": [
            "Xuất hiện các đốm màu xanh ô-liu đến nâu đen hình tròn trên mặt lá",
            "Mô lá bị bệnh dày lên, nhăn nheo và biến dạng",
            "Lá vàng sớm và rụng hàng loạt làm suy giảm khả năng quang hợp",
        ],
        "cause": "Nấm Venturia inaequalis phát triển mạnh trong điều kiện thời tiết ẩm ướt, mưa xuân kéo dài và nhiệt độ từ 15-24°C.",
        "treatment": [
            "Cắt tỉa cành thông thoáng để tán cây khô ráo nhanh sau mưa",
            "Thu gom và tiêu hủy lá rụng vào mùa thu để diệt nguồn nấm qua đông",
            "Phun thuốc trừ nấm gốc đồng hoặc lưu huỳnh vào giai đoạn đâm chồi",
        ],
    },
    "Apple___Black_rot": {
        "crop_vi": "Táo (Apple)",
        "disease_vi": "Bệnh thối đen lá (Black Rot)",
        "disease_en": "Black Rot",
        "is_healthy": False,
        "pathogen": "Nấm Botryosphaeria obtusa",
        "symptoms": [
            "Đốm lá 'mắt ếch' màu tím nhỏ, sau đó lan rộng thành đốm nâu tâm xám",
            "Vết bệnh viền đậm, đôi khi xuất hiện các chấm đen nhỏ li ti",
            "Lá bị nặng chuyển sang màu vàng và rụng sớm",
        ],
        "cause": "Nấm xâm nhập qua vết thương cơ học, vết xước do côn trùng hoặc phát triển từ cành chết và quả thối còn sót lại.",
        "treatment": [
            "Cắt bỏ toàn bộ cành khô, cành chết và quả khô đọng trên cây",
            "Khử trùng dụng cụ tỉa cành bằng cồn 70 độ",
            "Phun luân phiên thuốc phòng trừ nấm phổ rộng như Captan hoặc Mancozeb",
        ],
    },
    "Apple___Cedar_apple_rust": {
        "crop_vi": "Táo (Apple)",
        "disease_vi": "Bệnh gỉ sắt táo - bách xù (Cedar Apple Rust)",
        "disease_en": "Cedar Apple Rust",
        "is_healthy": False,
        "pathogen": "Nấm Gymnosporangium juniperi-virginianae",
        "symptoms": [
            "Đốm vàng cam sáng rực rỡ trên mặt trên phiến lá",
            "Mặt dưới lá xuất hiện các cấu trúc hình ống nhỏ (aecia) màu nâu",
            "Lá vàng úa và rụng non vào giữa mùa hè",
        ],
        "cause": "Nấm có vòng đời dị dưỡng luân phiên bắt buộc giữa cây táo và cây bách xù (Juniperus).",
        "treatment": [
            "Loại bỏ các bụi cây bách xù trong bán kính tối thiểu vài trăm mét nếu có thể",
            "Sử dụng các giống táo kháng bệnh",
            "Phun thuốc phòng nấm Myclobutanil từ khi chồi hé mở đến khi rụng cánh hoa",
        ],
    },
    "Apple___healthy": {
        "crop_vi": "Táo (Apple)",
        "disease_vi": "Lá táo khỏe mạnh",
        "disease_en": "Healthy Apple Leaf",
        "is_healthy": True,
        "pathogen": "Không có mầm bệnh",
        "symptoms": [
            "Phiến lá phẳng, xanh mướt, bóng mượt tự nhiên",
            "Gân lá phân nhánh đều, không có đốm hoại tử hay biến dạng",
            "Mép lá có răng cưa đều đặn, không bị quăn hay cháy mép",
        ],
        "cause": "Cây được chăm sóc cân đối về dinh dưỡng, đủ ánh sáng và điều kiện vi khí hậu lý tưởng.",
        "treatment": [
            "Duy trì chế độ tưới tiêu hợp lý và bón phân hữu cơ định kỳ",
            "Kiểm tra định kỳ để phát hiện sớm sâu bệnh hại chớm xuất hiện",
        ],
    },
    "Blueberry___healthy": {
        "crop_vi": "Việt quất (Blueberry)",
        "disease_vi": "Lá việt quất khỏe mạnh",
        "disease_en": "Healthy Blueberry Leaf",
        "is_healthy": True,
        "pathogen": "Không có mầm bệnh",
        "symptoms": [
            "Lá xanh thẫm, dai bóng, phân bố đều trên cành",
            "Không có vết đốm nâu, đốm đỏ hay cháy rìa lá",
        ],
        "cause": "Đất có độ pH axit thích hợp (4.5 - 5.5) và đủ độ ẩm thoát nước tốt.",
        "treatment": ["Duy trì độ chua đất thích hợp và lớp phủ hữu cơ bảo vệ ẩm rễ."],
    },
    "Cherry_(including_sour)___Powdery_mildew": {
        "crop_vi": "Anh đào (Cherry)",
        "disease_vi": "Bệnh phấn trắng (Powdery Mildew)",
        "disease_en": "Powdery Mildew",
        "is_healthy": False,
        "pathogen": "Nấm Podosphaera clandestina",
        "symptoms": [
            "Lớp phấn mịn màu trắng xám bao phủ cả hai mặt phiến lá",
            "Lá non bị co rúm, mép lá cong vênh lên trên",
            "Chồi non kém phát triển, còi cọc",
        ],
        "cause": "Độ ẩm không khí cao, bóng râm nhiều và nhiệt độ ấm áp 18-28°C.",
        "treatment": [
            "Cắt tỉa cành để tăng độ thông thoáng và nhận nhiều ánh nắng",
            "Phun dung dịch lưu huỳnh hữu cơ hoặc dầu neem khi bệnh chớm xuất hiện",
        ],
    },
    "Cherry_(including_sour)___healthy": {
        "crop_vi": "Anh đào (Cherry)",
        "disease_vi": "Lá anh đào khỏe mạnh",
        "disease_en": "Healthy Cherry Leaf",
        "is_healthy": True,
        "pathogen": "Không có mầm bệnh",
        "symptoms": ["Phiến lá xanh đậm, mép khía răng cưa mịn đều, bề mặt nhẵn bóng."],
        "cause": "Cây sinh trưởng tốt trong điều kiện đầy đủ dinh dưỡng.",
        "treatment": ["Tiếp tục chăm sóc và phòng ngừa định kỳ."],
    },
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": {
        "crop_vi": "Ngô / Bắp (Corn)",
        "disease_vi": "Bệnh đốm lá xám (Gray Leaf Spot)",
        "disease_en": "Gray Leaf Spot",
        "is_healthy": False,
        "pathogen": "Nấm Cercospora zeae-maydis",
        "symptoms": [
            "Vết bệnh hình chữ nhật hẹp dài chạy dọc song song giữa hai gân lá",
            "Ban đầu vết bệnh có màu rám nắng sau chuyển sang màu xám mốc",
            "Nhiều vết bệnh liên kết làm cháy khô toàn bộ phiến lá",
        ],
        "cause": "Độ ẩm kéo dài do sương mù, mưa phùn và tàn dư rơm rạ ngô chưa được cày vùi.",
        "treatment": [
            "Luân canh cây trồng khác họ trong tối thiểu 1-2 vụ",
            "Cày sâu chôn vùi tàn dư thân lá ngô vụ trước",
            "Sử dụng giống ngô lai kháng đốm lá xám",
        ],
    },
    "Corn_(maize)___Common_rust_": {
        "crop_vi": "Ngô / Bắp (Corn)",
        "disease_vi": "Bệnh gỉ sắt ngô (Common Rust)",
        "disease_en": "Common Rust",
        "is_healthy": False,
        "pathogen": "Nấm Puccinia sorghi",
        "symptoms": [
            "Các ổ nấm nổi sần sùi (pustules) hình bầu dục màu nâu đỏ gạch",
            "Ổ nấm rải rác ở cả mặt trên và mặt dưới phiến lá",
            "Khi vỡ ra giải phóng bụi bào tử màu nâu gỉ sắt",
        ],
        "cause": "Bào tử nấm lây lan theo gió trong điều kiện mát mẻ (16-25°C) và độ ẩm cao trên 95%.",
        "treatment": [
            "Trồng giống ngô kháng bệnh gỉ sắt có gen Rp",
            "Phun thuốc diệt nấm Triazole hoặc Strobilurin nếu bệnh bùng phát sớm trước trổ cờ",
        ],
    },
    "Corn_(maize)___Northern_Leaf_Blight": {
        "crop_vi": "Ngô / Bắp (Corn)",
        "disease_vi": "Bệnh cháy lá lớn (Northern Leaf Blight)",
        "disease_en": "Northern Leaf Blight",
        "is_healthy": False,
        "pathogen": "Nấm Exserohilum turcicum",
        "symptoms": [
            "Vết bệnh hình thoi dài như điếu thuốc lá (dài 3-15 cm)",
            "Tâm vết bệnh màu nâu xám, rìa màu sẫm",
            "Mặt dưới vết bệnh có lớp bụi bào tử màu xám sẫm khi trời ẩm",
        ],
        "cause": "Nấm qua đông trên tàn dư lá ngô, phát triển mạnh khi thời tiết ẩm ướt và mát mẻ.",
        "treatment": [
            "Vệ sinh đồng ruộng sau thu hoạch và luân canh",
            "Chọn giống kháng bệnh cháy lá lớn",
        ],
    },
    "Corn_(maize)___healthy": {
        "crop_vi": "Ngô / Bắp (Corn)",
        "disease_vi": "Lá ngô khỏe mạnh",
        "disease_en": "Healthy Corn Leaf",
        "is_healthy": True,
        "pathogen": "Không có mầm bệnh",
        "symptoms": ["Lá thon dài, xanh mướt, gân chính nổi rõ chắc khỏe, không vết đốm."],
        "cause": "Được cung cấp đủ đạm, nước và ánh sáng mặt trời.",
        "treatment": ["Duy trì quy trình bón phân cân đối N-P-K theo từng thời kỳ."],
    },
    "Grape___Black_rot": {
        "crop_vi": "Nho (Grape)",
        "disease_vi": "Bệnh thối đen lá nho (Black Rot)",
        "disease_en": "Black Rot",
        "is_healthy": False,
        "pathogen": "Nấm Guignardia bidwellii",
        "symptoms": [
            "Đốm tròn nhỏ màu nâu đỏ trên phiến lá, viền ngoài sẫm màu",
            "Xuất hiện các chấm đen nhỏ li ti (pycnidia) xếp vòng trong vết bệnh",
            "Làm thối khô và đen quắt cả quả nho",
        ],
        "cause": "Mưa xuân ấm áp làm nấm giải phóng bào tử bám vào chồi non và lá non.",
        "treatment": [
            "Tỉa cành tạo giàn thông thoáng đón ánh nắng chiếu vào thân giàn",
            "Thu dọn triệt để chùm nho khô quắt trên giàn từ vụ trước",
            "Phun thuốc diệt nấm định kỳ từ lúc chồi dài 10 cm",
        ],
    },
    "Grape___Esca_(Black_Measles)": {
        "crop_vi": "Nho (Grape)",
        "disease_vi": "Bệnh sọc lá Esca / Đốm đen (Esca)",
        "disease_en": "Esca (Black Measles)",
        "is_healthy": False,
        "pathogen": "Tổ hợp nấm Phaeomoniella chlamydospora & Fomitiporia",
        "symptoms": [
            "Hoa văn sọc vằn da hổ (tiger-stripe) màu vàng/nâu giữa các gân lá",
            "Các gân lá vẫn giữ màu xanh tạo độ tương phản rõ rệt",
            "Mô lá bị cháy khô từ mép vào tâm phiến lá",
        ],
        "cause": "Tổ hợp nấm mộc mục gỗ xâm nhập qua các vết cắt cành trong mùa đông.",
        "treatment": [
            "Quét sơn keo bảo vệ vết cắt tỉa cành lớn ngay sau khi bấm cành",
            "Loại bỏ và tiêu hủy các cây nho già bị mục rỗng gốc",
        ],
    },
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": {
        "crop_vi": "Nho (Grape)",
        "disease_vi": "Bệnh đốm mắt chim / Cháy lá (Leaf Blight)",
        "disease_en": "Leaf Blight",
        "is_healthy": False,
        "pathogen": "Nấm Pseudocercospora vitis",
        "symptoms": [
            "Các vết đốm góc cạnh màu nâu đen kích thước không đều",
            "Mặt dưới phiến lá xuất hiện lớp nấm mịn như nhung màu nâu oliu",
            "Lá già phía gốc bị cháy xơ và rụng sớm",
        ],
        "cause": "Độ ẩm cao vào cuối mùa hè và mật độ cành lá quá dày đặc.",
        "treatment": [
            "Tỉa bớt lá già dưới gốc để tăng lưu thông gió",
            "Phun thuốc trừ nấm gốc Mancozeb hoặc Copper Oxychloride",
        ],
    },
    "Grape___healthy": {
        "crop_vi": "Nho (Grape)",
        "disease_vi": "Lá nho khỏe mạnh",
        "disease_en": "Healthy Grape Leaf",
        "is_healthy": True,
        "pathogen": "Không có mầm bệnh",
        "symptoms": ["Lá hình tim chia thùy đẹp mắt, màu xanh mượt mà, gân lá khỏe khoắn."],
        "cause": "Cây sinh trưởng trên đất thoát nước tốt và đầy đủ dinh dưỡng vi lượng.",
        "treatment": ["Duy trì kiểm tra sâu rầy và nấm giàn."],
    },
    "Orange___Haunglongbing_(Citrus_greening)": {
        "crop_vi": "Cam / Quýt (Orange)",
        "disease_vi": "Bệnh vàng lá gân xanh (Citrus Greening - HLB)",
        "disease_en": "Huanglongbing (Citrus Greening)",
        "is_healthy": False,
        "pathogen": "Vi khuẩn Candidatus Liberibacter asiaticus",
        "symptoms": [
            "Lá vàng loang lổ không đối xứng (blotchy mottle)",
            "Gân lá nổi gồ ghề, đôi khi bị nứt và hóa bần",
            "Lá nhỏ hẹp, mọc dựng đứng như tai thỏ",
            "Quả méo mó, tâm lệch và có vị đắng",
        ],
        "cause": "Lây truyền chủ yếu qua rầy chổng cánh (Diaphorina citri) và mắt ghép nhiễm bệnh.",
        "treatment": [
            "Tiêu hủy triệt để cây bệnh nặng để ngăn chặn nguồn lây",
            "Phun thuốc phòng trừ rầy chổng cánh vào các đợt cây ra đọt non",
            "Sử dụng cây giống sạch bệnh được chứng nhận từ vườn ươm cách ly",
        ],
    },
    "Peach___Bacterial_spot": {
        "crop_vi": "Đào (Peach)",
        "disease_vi": "Bệnh đốm vi khuẩn (Bacterial Spot)",
        "disease_en": "Bacterial Spot",
        "is_healthy": False,
        "pathogen": "Vi khuẩn Xanthomonas arboricola pv. pruni",
        "symptoms": [
            "Đốm nhỏ dạng góc cạnh màu tím đen úng nước trên phiến lá",
            "Tâm vết bệnh khô đi và rụng ra tạo các lỗ thủng như đạn bắn (shot-hole)",
            "Lá vàng rụng sớm, quả nứt nẻ chảy gôm",
        ],
        "cause": "Mưa gió mạnh đưa vi khuẩn xâm nhập qua lỗ khí khổng và vết xước do cát gió.",
        "treatment": [
            "Tránh bón thừa đạm làm cành lá quá mềm yếu",
            "Phun hợp chất gốc đồng liều lượng thấp hoặc Oxytetracycline",
        ],
    },
    "Peach___healthy": {
        "crop_vi": "Đào (Peach)",
        "disease_vi": "Lá đào khỏe mạnh",
        "disease_en": "Healthy Peach Leaf",
        "is_healthy": True,
        "pathogen": "Không có mầm bệnh",
        "symptoms": ["Lá thon dài hình mũi mác, bề mặt bóng láng, viền răng cưa sắc nét."],
        "cause": "Chăm sóc tốt, tỉa cành thoáng đón nắng.",
        "treatment": ["Duy trì chăm sóc và theo dõi sâu đục thân."],
    },
    "Pepper,_bell___Bacterial_spot": {
        "crop_vi": "Ớt chuông (Bell Pepper)",
        "disease_vi": "Bệnh đốm lá vi khuẩn (Bacterial Spot)",
        "disease_en": "Bacterial Spot",
        "is_healthy": False,
        "pathogen": "Vi khuẩn Xanthomonas vesicatoria",
        "symptoms": [
            "Vết đốm úng nước nhỏ màu xanh sẫm sau chuyển thành nâu sẫm",
            "Vết bệnh có viền quầng vàng mỏng xung quanh",
            "Lá vàng nhanh chóng và rụng hàng loạt từ dưới gốc lên ngọn",
        ],
        "cause": "Vi khuẩn lây lan mạnh qua giọt bắn nước mưa hoặc hệ thống tưới phun mưa trên cao.",
        "treatment": [
            "Chuyển sang tưới nhỏ giọt dưới gốc, không làm ướt phiến lá",
            "Sử dụng hạt giống đã khử trùng nhiệt hoặc xử lý thuốc bảo vệ",
            "Phun hỗn hợp Đồng hydroxide luân phiên để kiềm chế vi khuẩn",
        ],
    },
    "Pepper,_bell___healthy": {
        "crop_vi": "Ớt chuông (Bell Pepper)",
        "disease_vi": "Lá ớt chuông khỏe mạnh",
        "disease_en": "Healthy Bell Pepper Leaf",
        "is_healthy": True,
        "pathogen": "Không có mầm bệnh",
        "symptoms": ["Lá hình trứng thuôn, màu xanh đậm mướt, bản lá phẳng đều, không vết thâm."],
        "cause": "Đầy đủ ánh sáng, đất giàu mùn và thoát nước tốt.",
        "treatment": ["Duy trì bón phân hữu cơ và tưới gốc đều đặn."],
    },
    "Potato___Early_blight": {
        "crop_vi": "Khoai tây (Potato)",
        "disease_vi": "Bệnh đốm vòng / Cháy lá sớm (Early Blight)",
        "disease_en": "Early Blight",
        "is_healthy": False,
        "pathogen": "Nấm Alternaria solani",
        "symptoms": [
            "Các đốm tròn nâu sẫm có các đường gân đồng tâm như bia bắn (target-board)",
            "Quầng vàng bao quanh vết bệnh lan dần ra ngoài",
            "Lá khô giòn, quăn mép và chết dần từ tầng lá dưới",
        ],
        "cause": "Thời tiết ấm áp (24-29°C) xen kẽ giữa các đợt mưa nắng thất thường.",
        "treatment": [
            "Luân canh với cây trồng không thuộc họ Cà (Solanaceae)",
            "Dọn sạch tàn dư thân cây sau thu hoạch củ",
            "Phun thuốc phòng trừ nấm Chlorothalonil hoặc Azoxystrobin",
        ],
    },
    "Potato___Late_blight": {
        "crop_vi": "Khoai tây (Potato)",
        "disease_vi": "Bệnh mốc sương / Cháy lá muộn (Late Blight)",
        "disease_en": "Late Blight",
        "is_healthy": False,
        "pathogen": "Oomycete Phytophthora infestans",
        "symptoms": [
            "Vết thâm ủng nước màu xanh xám to bất định ở chóp hoặc mép lá",
            "Vết bệnh chuyển nhanh sang nâu đen ẩm ướt",
            "Mặt dưới phiến lá có viền tơ nấm màu trắng mịn bao quanh vết thâm",
            "Thân cây thối nhũn gãy gục trong vài ngày",
        ],
        "cause": "Độ ẩm không khí bão hòa trên 90% kết hợp nhiệt độ mát mẻ 15-20°C kéo dài.",
        "treatment": [
            "Phun phòng thuốc diệt nấm thấm sâu (Metalaxyl, Mancozeb) ngay khi có sương ẩm",
            "Sử dụng củ giống kháng bệnh và tiêu hủy ngay cây chớm phát bệnh",
        ],
    },
    "Potato___healthy": {
        "crop_vi": "Khoai tây (Potato)",
        "disease_vi": "Lá khoai tây khỏe mạnh",
        "disease_en": "Healthy Potato Leaf",
        "is_healthy": True,
        "pathogen": "Không có mầm bệnh",
        "symptoms": ["Lá kép lông chim xanh tươi, phiến lá dày, mép lá cong tự nhiên không tì vết."],
        "cause": "Đất tơi xốp, vun gốc kỹ và không bị đọng nước.",
        "treatment": ["Vun xới gốc và kiểm tra mặt dưới lá định kỳ."],
    },
    "Raspberry___healthy": {
        "crop_vi": "Mâm xôi (Raspberry)",
        "disease_vi": "Lá mâm xôi khỏe mạnh",
        "disease_en": "Healthy Raspberry Leaf",
        "is_healthy": True,
        "pathogen": "Không có mầm bệnh",
        "symptoms": ["Lá kép 3-5 lá chét, xanh bóng mặt trên, có lớp lông tơ trắng mịn mặt dưới."],
        "cause": "Đủ độ ẩm và giàn leo nâng đỡ thông thoáng.",
        "treatment": ["Tỉa cành vượt và duy trì phủ gốc."],
    },
    "Soybean___healthy": {
        "crop_vi": "Đậu nành (Soybean)",
        "disease_vi": "Lá đậu nành khỏe mạnh",
        "disease_en": "Healthy Soybean Leaf",
        "is_healthy": True,
        "pathogen": "Không có mầm bệnh",
        "symptoms": ["Lá chét hình trứng màu xanh ngọc bích, phủ lớp lông mịn óng ả."],
        "cause": "Nốt sần rễ cố định đạm tốt, rễ khỏe mạnh.",
        "treatment": ["Bảo đảm độ ẩm giai đoạn ra hoa đậu quả."],
    },
    "Squash___Powdery_mildew": {
        "crop_vi": "Bí / Bí đỏ (Squash)",
        "disease_vi": "Bệnh phấn trắng bí (Powdery Mildew)",
        "disease_en": "Powdery Mildew",
        "is_healthy": False,
        "pathogen": "Nấm Podosphaera xanthii",
        "symptoms": [
            "Mảng phấn trắng xóa như rắc bột mì phủ đầy hai mặt lá và cuống lá",
            "Lá bị nhiễm bệnh chuyển vàng úa, khô giòn và rụng sớm",
            "Quả bị cháy nắng do mất tán lá che mát",
        ],
        "cause": "Nhiệt độ ấm (20-27°C) và không khí khô nhưng có bóng râm hoặc râm mát.",
        "treatment": [
            "Trồng khoảng cách rộng để lá nhận nhiều nắng chiếu trực tiếp",
            "Phun dung dịch baking soda pha loãng với dầu thực vật hoặc thuốc trừ nấm hữu cơ",
        ],
    },
    "Strawberry___Leaf_scorch": {
        "crop_vi": "Dâu tây (Strawberry)",
        "disease_vi": "Bệnh cháy đốm lá dâu tây (Leaf Scorch)",
        "disease_en": "Leaf Scorch",
        "is_healthy": False,
        "pathogen": "Nấm Diplocarpon earlianum",
        "symptoms": [
            "Vô số đốm nhỏ màu tím tía đường kính 1-5 mm trên phiến lá",
            "Đốm bệnh phát triển không có viền rõ rệt, liên kết làm cả phiến lá chuyển màu tím sẫm",
            "Mép lá cong gập lên và cháy khô xém",
        ],
        "cause": "Tưới nước đọng lâu trên lá dâu tây và tàn dư lá bệnh không được dọn.",
        "treatment": [
            "Cắt tỉa toàn bộ lá già, lá khô sau mỗi đợt thu hoạch quả",
            "Phun thuốc trừ nấm gốc Captan hoặc Myclobutanil bảo vệ chồi mới",
        ],
    },
    "Strawberry___healthy": {
        "crop_vi": "Dâu tây (Strawberry)",
        "disease_vi": "Lá dâu tây khỏe mạnh",
        "disease_en": "Healthy Strawberry Leaf",
        "is_healthy": True,
        "pathogen": "Không có mầm bệnh",
        "symptoms": ["Lá kép 3 lá chét xanh biếc, mép khía răng cưa to đều, cuống dài khỏe."],
        "cause": "Đất xốp thoát nước, phủ màng nilong luống sạch sẽ.",
        "treatment": ["Tưới nước gốc và tỉa bớt ngó dâu thừa."],
    },
    "Tomato___Bacterial_spot": {
        "crop_vi": "Cà chua (Tomato)",
        "disease_vi": "Bệnh đốm vi khuẩn cà chua (Bacterial Spot)",
        "disease_en": "Bacterial Spot",
        "is_healthy": False,
        "pathogen": "Vi khuẩn Xanthomonas campestris pv. vesicatoria",
        "symptoms": [
            "Vết đốm nhỏ màu nâu đen ngậm nước hình tròn hoặc góc cạnh",
            "Vết bệnh có quầng vàng hẹp bao quanh, tâm vết bệnh có thể bị thủng",
            "Lá vàng úa nhanh và rụng nhiều làm trơ trọi thân cây",
        ],
        "cause": "Vi khuẩn lan truyền qua giọt nước mưa, tưới phun và dụng cụ làm vườn.",
        "treatment": [
            "Dùng hạt giống sạch bệnh hoặc ngâm hạt nước ấm 50°C trong 25 phút",
            "Phun thuốc kháng khuẩn hoặc hợp chất đồng luân phiên với Mancozeb",
        ],
    },
    "Tomato___Early_blight": {
        "crop_vi": "Cà chua (Tomato)",
        "disease_vi": "Bệnh đốm vòng / Cháy lá sớm (Early Blight)",
        "disease_en": "Early Blight",
        "is_healthy": False,
        "pathogen": "Nấm Alternaria solani",
        "symptoms": [
            "Xuất hiện các đốm tròn nâu sẫm trên lá già với các vòng tròn đồng tâm",
            "Có quầng sáng màu vàng bao quanh từng vết đốm",
            "Lá vàng dần từ phía dưới gốc và khô rụng dần, cây còi cọc",
        ],
        "cause": "Nấm Alternaria solani phát triển mạnh khi thời tiết ẩm ướt, nhiệt độ ấm 24-29°C.",
        "treatment": [
            "Loại bỏ và tiêu hủy các lá già sát gốc bị nhiễm bệnh",
            "Sử dụng thuốc trừ nấm gốc đồng, Chlorothalonil hoặc Difenoconazole",
            "Cải thiện độ thông thoáng luống cây và ánh sáng mặt trời",
        ],
    },
    "Tomato___Late_blight": {
        "crop_vi": "Cà chua (Tomato)",
        "disease_vi": "Bệnh mốc sương / Cháy lá muộn (Late Blight)",
        "disease_en": "Late Blight",
        "is_healthy": False,
        "pathogen": "Oomycete Phytophthora infestans",
        "symptoms": [
            "Vết đốm úng nước lớn màu xanh xám loang lổ trên phiến lá",
            "Vết bệnh lan nhanh thành mảng nâu đen nhũn ướt khi trời mưa",
            "Mặt dưới vết bệnh có lớp nấm trắng mịn như phấn lúc sáng sớm",
        ],
        "cause": "Độ ẩm cao kết hợp nhiệt độ mát mẻ 15-22°C tạo điều kiện bùng phát cực nhanh.",
        "treatment": [
            "Phun thuốc phòng ngừa nhóm Ridomil Gold hoặc Cymoxanil",
            "Cách ly và tiêu hủy khẩn cấp cây bệnh để tránh lây nhiễm cả vườn",
        ],
    },
    "Tomato___Leaf_Mold": {
        "crop_vi": "Cà chua (Tomato)",
        "disease_vi": "Bệnh mốc lá cà chua (Leaf Mold)",
        "disease_en": "Leaf Mold",
        "is_healthy": False,
        "pathogen": "Nấm Passalora fulva (Cladosporium fulvum)",
        "symptoms": [
            "Đốm vàng nhạt ranh giới không rõ trên mặt trên phiến lá",
            "Mặt dưới phiến lá tương ứng có lớp mốc nhung màu nâu oliu dày đặc",
            "Lá quăn queo, chết khô nhưng vẫn bám dính trên thân",
        ],
        "cause": "Độ ẩm nhà kính trên 85% và kém thông gió.",
        "treatment": [
            "Tăng cường quạt thông gió trong nhà lưới/nhà kính",
            "Giảm mật độ trồng và giữ gốc cây luôn khô thoáng",
        ],
    },
    "Tomato___Septoria_leaf_spot": {
        "crop_vi": "Cà chua (Tomato)",
        "disease_vi": "Bệnh đốm mắt chim Septoria (Septoria Leaf Spot)",
        "disease_en": "Septoria Leaf Spot",
        "is_healthy": False,
        "pathogen": "Nấm Septoria lycopersici",
        "symptoms": [
            "Nhiều đốm tròn nhỏ đường kính 2-3 mm có tâm màu xám trắng",
            "Viền ngoài vết bệnh màu nâu đen đậm sắc nét",
            "Có các chấm đen li ti ở trung tâm vết bệnh (thể quả nấm)",
        ],
        "cause": "Bào tử nấm bắn từ đất lên các tầng lá thấp khi trời mưa to.",
        "treatment": [
            "Trải màng phủ nông nghiệp che kín đất quanh gốc",
            "Cắt tỉa các cành lá nằm sát mặt đất dưới 30 cm",
        ],
    },
    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "crop_vi": "Cà chua (Tomato)",
        "disease_vi": "Bệnh nhện đỏ hai chấm hại lá (Spider Mites)",
        "disease_en": "Two-spotted Spider Mite",
        "is_healthy": False,
        "pathogen": "Nhện đỏ Tetranychus urticae",
        "symptoms": [
            "Vô số chấm vàng li ti liếm bạc màu trên mặt trên phiến lá",
            "Mặt dưới lá có màng tơ mỏng mịn giăng chằng chịt",
            "Lá chuyển màu vàng xỉn, đồng thau và rụng sớm",
        ],
        "cause": "Thời tiết nắng nóng, khô hạn kéo dài tạo điều kiện nhện đỏ sinh sản bùng nổ.",
        "treatment": [
            "Phun nước áp lực mạnh vào mặt dưới lá để rửa trôi nhện và tơ",
            "Sử dụng dầu khoáng nông nghiệp hoặc thả thiên địch bọ trĩ ăn nhện",
        ],
    },
    "Tomato___Target_Spot": {
        "crop_vi": "Cà chua (Tomato)",
        "disease_vi": "Bệnh đốm đích (Target Spot)",
        "disease_en": "Target Spot",
        "is_healthy": False,
        "pathogen": "Nấm Corynespora cassiicola",
        "symptoms": [
            "Các đốm tròn nâu có vòng đồng tâm và quầng vàng bao quanh",
            "Tâm vết bệnh thường mỏng dần và rách thủng",
            "Lây lan lên cả thân và gây thối lõm trên vỏ quả",
        ],
        "cause": "Nhiệt độ ấm và độ ẩm không khí rất cao.",
        "treatment": [
            "Tỉa lá thoáng và giữ khoảng cách hàng cây hợp lý",
            "Phun thuốc gốc Azoxystrobin hoặc Difenoconazole",
        ],
    },
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "crop_vi": "Cà chua (Tomato)",
        "disease_vi": "Bệnh virus xoăn vàng lá (TYLCV)",
        "disease_en": "Tomato Yellow Leaf Curl Virus",
        "is_healthy": False,
        "pathogen": "Begomovirus (TYLCV)",
        "symptoms": [
            "Lá đọt non xoăn tít lại, mép lá cong ngược lên hình lòng máng",
            "Phiến lá biến màu vàng chanh, kích thước lá teo nhỏ dị dạng",
            "Cây lùn còi cọc, hoa bị rụng không thể đậu quả",
        ],
        "cause": "Lây truyền duy nhất qua bọ phấn trắng (Bemisia tabaci).",
        "treatment": [
            "Dùng bẫy dính màu vàng để bẫy bọ phấn trắng trong ruộng",
            "Trùm lưới chắn côn trùng 50 mesh cho nhà màng",
            "Nhổ bỏ ngay cây bệnh đem chôn tiêu hủy",
        ],
    },
    "Tomato___Tomato_mosaic_virus": {
        "crop_vi": "Cà chua (Tomato)",
        "disease_vi": "Bệnh virus khảm lá cà chua (ToMV)",
        "disease_en": "Tomato Mosaic Virus",
        "is_healthy": False,
        "pathogen": "Tobamovirus (ToMV)",
        "symptoms": [
            "Phiến lá loang lổ các mảng xanh đậm xen lẫn mảng xanh nhạt/vàng",
            "Lá bị phồng rộp, biến dạng hình lá dương xỉ hoặc dải hẹp",
            "Cây phát triển không đều, quả chín loang lổ sần sùi",
        ],
        "cause": "Virus lây truyền cơ học rất dễ dàng qua tay người làm vườn, dụng cụ tỉa cành và tàn thuốc lá.",
        "treatment": [
            "Rửa tay bằng xà phòng sát khuẩn trước khi chăm sóc cây",
            "Không hút thuốc lá khi vào vườn cà chua",
            "Sử dụng giống cà chua có gen kháng ToMV (gen Tm-2)",
        ],
    },
    "Tomato___healthy": {
        "crop_vi": "Cà chua (Tomato)",
        "disease_vi": "Lá cà chua khỏe mạnh",
        "disease_en": "Healthy Tomato Leaf",
        "is_healthy": True,
        "pathogen": "Không có mầm bệnh",
        "symptoms": [
            "Lá kép lông chim xanh đậm tươi tốt, phủ lông mịn đặc trưng",
            "Mép lá có răng cưa đều, không vết thâm, không xoăn quăn",
            "Thân cành cứng cáp, sinh trưởng sinh dưỡng cân đối",
        ],
        "cause": "Chăm sóc đúng kỹ thuật, đủ nắng, thoát nước tốt và dinh dưỡng đa vi lượng cân đối.",
        "treatment": [
            "Duy trì tưới nước đều đặn vào buổi sáng ở phần gốc",
            "Bón phân hữu cơ hoai mục và phòng ngừa định kỳ",
        ],
    },
}


def get_disease_info(class_name: str) -> Dict[str, Any]:
    """Retrieve structured botanical information for a PlantVillage class.

    Args:
        class_name: Raw label string (e.g. 'Tomato___Early_blight').

    Returns:
        Dictionary containing botanical metadata, symptoms, causes, and treatments.
    """
    clean_name = class_name.strip()
    if clean_name in BOTANICAL_DISEASE_INFO:
        return BOTANICAL_DISEASE_INFO[clean_name]

    # Attempt case-insensitive or partial match
    for key, data in BOTANICAL_DISEASE_INFO.items():
        if key.lower() == clean_name.lower():
            return data

    # Fallback for unrecognized classes
    parts = clean_name.split("___")
    crop_raw = parts[0].replace("_", " ").title() if len(parts) > 0 else "Cây trồng"
    disease_raw = parts[1].replace("_", " ").title() if len(parts) > 1 else "Chưa xác định"
    is_healthy = "healthy" in clean_name.lower()

    return {
        "crop_vi": f"{crop_raw}",
        "disease_vi": f"{'Lành tính (Khỏe mạnh)' if is_healthy else disease_raw}",
        "disease_en": disease_raw,
        "is_healthy": is_healthy,
        "pathogen": "Không có mầm bệnh" if is_healthy else "Đang cập nhật",
        "symptoms": ["Phiến lá biểu hiện đặc trưng theo nhãn phân lớp."] if not is_healthy else ["Lá phát triển bình thường, màu sắc tươi tắn."],
        "cause": "Cần thêm dữ liệu chuyên sâu." if not is_healthy else "Cây được chăm sóc đầy đủ dinh dưỡng.",
        "treatment": ["Tham khảo chuyên gia nông nghiệp địa phương."] if not is_healthy else ["Duy trì chăm sóc bình thường."],
    }

