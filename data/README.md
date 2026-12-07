# بيانات محطة فحص الشتاء

| البيانات | الموقع |
|---|---|
| تصنيف حالة نقشة الإطارات | [أرشيف الإطارات](tires/archive%20%281%29.zip) |
| كشف طفاية الحريق | [إعداد YOLO مع صور وجود وغياب الطفاية](inspection_yolo/fire_extinguisher/detection.yaml) |
| كشف المثلث العاكس | [إعداد YOLO للمثلثات](inspection_yolo/warning_triangle/detection.yaml) |
| كشف اللوحات الأردنية المصوّرة | [إعداد YOLO للوحات الأردنية](inspection_yolo/license_plate_jordan_real/data.yaml) |
| كشف اللوحات الأردنية المركّبة وقراءة أرقامها | [إعداد YOLO للصور المركّبة](inspection_yolo/license_plate_jordan/data.yaml) |
| كشف اللوحات الإضافية | [إعداد YOLO للصور الإضافية](inspection_yolo/license_plate_extra/data.yaml) |

[دليل بيانات YOLO](inspection_yolo/README.md) يوضح الأعداد، والتقسيمات، والمصادر لكل مجموعة. الأرشيفات الأصلية موجودة في `_sources`، ومنها [أرشيف اللوحات الإضافية](_sources/archive.zip)، ونسخة مصدر المثلث في `triangle-source.download`. عينات تدريب مصنّف الطفاية السابق موجودة في `extinguisher`.
