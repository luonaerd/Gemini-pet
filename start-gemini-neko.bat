@echo off
title Gemini Neko Desktop Pet
cd /d "E:\gemini-neko-pet"
echo Starting Gemini Neko Desktop Pet (dsh-pet standalone + P2 companion)...
start /b "" pyw -3 "E:\gemini-neko-pet\scripts\pet_companion.py"
node "E:\gemini-neko-pet\runtime\node_modules\dsh-pet\lib\standalone.js" --dsh
pause
