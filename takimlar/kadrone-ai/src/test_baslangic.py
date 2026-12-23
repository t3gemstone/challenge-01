"""O1 açılışında kamera seçimi. HDMI ve cihaz bağlantıları taklit edilir."""
from unittest.mock import Mock,patch
from hdmi import select_source
from hdmi_kontrol import Controls,LEFT
from kaynaklar import arguments,choices

usb=dict(kind='USB',name='USB · video2',device=2,formats=['YUYV'])
csi=dict(kind='V4L2',name='V4L2 · video5',device=5,formats=['NV12'])

def select(rows,events,expected,connected=None):
    display=Mock()
    c=Controls()
    try:
        with patch('kaynaklar.discover',return_value=rows):
            assert arguments([])==choices(rows)==arguments(['--sec'])
            menu=arguments([])
        with patch('hdmi.STATUS') as status,patch('kaynaklar.discover',return_value=connected or rows),patch.object(c.keyboard,'poll',side_effect=events):
            status.read_text.return_value='connected'
            assert select_source(display,c,menu)==expected
            assert display.draw.called and not c.keyboard.picking
    finally:c.keyboard.close()

if __name__=='__main__':
    enter=[(28,0,0)]
    select([usb],[[],enter],usb)
    select([usb,csi],[[(108,0,0)],enter],csi)
    select([usb,csi],[[(LEFT,100,265)]],csi)
    select([], [enter,[(LEFT,900,44)],enter],usb,[usb])
    select([usb],[enter,enter],csi,[csi])
    print('Açılış testleri geçti')
