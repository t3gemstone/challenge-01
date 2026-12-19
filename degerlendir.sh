#!/bin/bash
echo "AnkaraEdgeAI - Endustriyel Motor Anomali Tespiti Testi Baslatiliyor..."
python3 takimlar/AnkaraEdgeAI/src/main.py takimlar/AnkaraEdgeAI/test-seti/sensor_verileri.csv
echo "Test Basariyla Tamamlandi."
