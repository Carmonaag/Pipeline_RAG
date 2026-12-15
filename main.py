import os
from pathlib import Path

import streamlit as st

from config import config
from rag_pipeline import RAGPipeline


def sanitize_upload_filename(filename: str) -> str:
    """Extrai apenas o nome base seguro de um arquivo enviado via upload."""
    if not filename or not isinstance(filename, str):
        raise ValueError("Nome de arquivo inválido.")
    normalized = filename.replace("\\", "/")
    base = Path(normalized).name.strip()
    if not base or base in {".", ".."}:
        raise ValueError(f"Nome de arquivo inseguro rejeitado: {filename!r}")
    return base


def build_safe_upload_path(data_dir: str, filename: str) -> Path:
    """Resolve o destino dentro de ``data_dir`` impedindo path traversal."""
    root = Path(data_dir).resolve()
    safe_name = sanitize_upload_filename(filename)
    destination = (root / safe_name).resolve()
    if root not in destination.parents:
        raise ValueError(f"Caminho fora do diretório permitido: {filename!r}")
    return destination


@st.cache_resource
def get_pipeline():
    """Cria e retorna uma única instância do RAGPipeline (cached)."""
    return RAGPipeline()


def main():
    st.set_page_config(page_title="Pipeline RAG", page_icon="🤖")
    st.title("🤖 Pipeline RAG com Streamlit")

    # Instancia a RAGPipeline com tratamento de erro inicial
    try:
        pipeline = get_pipeline()
    except Exception as e:
        st.error(f"Erro crítico ao iniciar o sistema: {e}")
        st.info("Verifique se o arquivo .env está configurado corretamente.")
        return

    stats = pipeline.get_collection_stats()
    st.caption(
        f"Modelo ativo: `{stats['model_name']}` · Coleção: `{stats['collection_name']}` · "
        f"Chunks indexados: **{stats['points_count']}**"
    )

    st.sidebar.title("📂 Upload de Documentos")

    supported_formats = [
        "txt",
        "pdf",
        "md",
        "docx",
        "html",
        "csv",
        "xlsx",
        "xls",
        "mp3",
        "wav",
        "m4a",
        "mp4",
        "avi",
        "mov",
    ]

    st.sidebar.info(
        f"**Formatos suportados:**\n\n"
        f"📄 Documentos: TXT, PDF, MD, DOCX, HTML\n\n"
        f"📊 Dados: CSV, XLSX\n\n"
        f"🎵 Áudio: MP3, WAV, M4A\n\n"
        f"🎬 Vídeo: MP4, AVI, MOV\n\n"
        f"⚠️ Limite: {config.MAX_FILE_SIZE_MB}MB por arquivo"
    )

    clear_existing = st.sidebar.checkbox("Substituir índice anterior", value=True)

    uploaded_files = st.sidebar.file_uploader(
        "Faça o upload de seus documentos aqui",
        accept_multiple_files=True,
        type=supported_formats,
    )

    if uploaded_files:
        file_paths = []
        os.makedirs(config.DATA_DIR, exist_ok=True)
        max_size_bytes = config.MAX_FILE_SIZE_MB * 1024 * 1024

        for uploaded_file in uploaded_files:
            if uploaded_file.size > max_size_bytes:
                st.sidebar.warning(
                    f"⚠️ Arquivo {uploaded_file.name} excede o limite de {config.MAX_FILE_SIZE_MB}MB e foi ignorado."
                )
                continue

            try:
                safe_path = build_safe_upload_path(config.DATA_DIR, uploaded_file.name)
            except ValueError as err:
                st.sidebar.warning(f"⚠️ Arquivo ignorado: {err}")
                continue

            with open(safe_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            file_paths.append(str(safe_path))

        if file_paths:
            st.sidebar.success(f"{len(file_paths)} documento(s) salvo(s) temporariamente.")

            if st.sidebar.button("Processar Documentos"):
                with st.spinner("Processando documentos e gerando embeddings..."):
                    try:
                        pipeline.add_documents(file_paths, clear_existing=clear_existing)
                        st.sidebar.success("✅ Documentos processados e indexados com sucesso!")
                    except Exception as e:
                        st.sidebar.error(f"Erro ao processar documentos: {e}")

    st.divider()
    st.header("💬 Faça uma pergunta")
    question = st.text_input("Sobre o que você quer saber?")

    if st.button("Obter Resposta", type="primary"):
        if not question:
            st.warning("⚠️ Por favor, digite uma pergunta.")
        else:
            with st.spinner("🧠 Pensando na resposta..."):
                answer = pipeline.answer(question)
                st.success("Resposta:")
                st.markdown(answer)


if __name__ == "__main__":
    main()
