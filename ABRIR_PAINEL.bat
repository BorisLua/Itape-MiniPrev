@echo off
chcp 65001 >nul
title Itape-MiniPrev - Painel
cd /d "%~dp0"

where python >nul 2>&1
if errorlevel 1 (
  echo.
  echo  [ERRO] Python nao foi encontrado neste computador.
  echo  Instale em https://www.python.org/downloads/ marcando
  echo  a opcao "Add python.exe to PATH" e tente de novo.
  echo.
  pause
  exit /b 1
)

curl.exe -s --max-time 2 http://127.0.0.1:8000/api/v1/health >nul 2>&1
if not errorlevel 1 goto abrir

echo Iniciando o servidor do Itape-MiniPrev...
echo Uma janela separada vai abrir: NAO feche aquela janela
echo enquanto estiver usando o painel.
start "Itape-MiniPrev - servidor (nao feche)" cmd /k python server.py
ping -n 3 127.0.0.1 >nul

:abrir
start "" http://127.0.0.1:8000/admin.html

echo.
echo Painel aberto no navegador: http://127.0.0.1:8000/admin.html
echo Pagina publica (visitantes): http://127.0.0.1:8000
echo Para encerrar: feche a janela do servidor e este aviso.
ping -n 7 127.0.0.1 >nul
