@echo off
cd /d "%~dp0"
call train_cnn.cmd --improve %*
