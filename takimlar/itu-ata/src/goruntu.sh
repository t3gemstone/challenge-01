#!/usr/bin/env bash
# Yer istasyonunda canli goruntuyu acar; ustune kademe / risk / kayip yazisi basar.
# Once yer.py calisiyor olmali (yazi dosyasini o olusturur).
export DISPLAY=${DISPLAY:-:0}
SDP=$(mktemp --suffix=.sdp)
printf 'v=0\no=- 0 0 IN IP4 127.0.0.1\ns=gemstone\nc=IN IP4 127.0.0.1\nt=0 0\nm=video 5610 RTP/AVP 96\na=rtpmap:96 H264/90000\n' > "$SDP"
[ -f /tmp/gemstone_durum.txt ] || echo "yer.py bekleniyor" > /tmp/gemstone_durum.txt
YAZI="drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:textfile=/tmp/gemstone_durum.txt:reload=1:expansion=none:x=10:y=10:fontsize=h/22:fontcolor=yellow:box=1:boxcolor=black@0.6"
exec ffplay -loglevel warning -flags low_delay -framedrop -protocol_whitelist file,udp,rtp -i "$SDP" -vf "$YAZI"
