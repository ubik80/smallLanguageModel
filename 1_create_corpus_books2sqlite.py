from database_read_write import Sentence, get_sqlite_session
import pypdf as pdf
import re
from os import listdir
from os.path import isfile

corpus_session = get_sqlite_session('corpus')
corpus_session.query(Sentence).delete()

path = 'books/'
list_dir = listdir(path)
pdf_files = [f for f in list_dir if isfile(path+f) and f[-4:] == '.pdf']

for file_name in pdf_files:
    reader = pdf.PdfReader(path+file_name)
    pages = []
    for page in reader.pages:
        pages.append(page.extract_text())
    book = ' '.join(pages)
    book = book.replace('\n', ' ')
    book = book.replace('" "', ' ')
    book = re.sub('\\s+', ' ', book)
    book = re.sub('’', '\'', book)
    book = re.sub('“', '\"', book)
    book = re.sub('”', '\"', book)
    regexMatch = re.findall(r'[^.!?]+[.!?]', book)
    sentences = [match.strip() for match in regexMatch if len(match) > 15]
    sentences = [sentence + ' ' for sentence in sentences]

    # sentences_refined = []
    # for sentence in sentences:
    #     sentence = sentence.replace('" "', '"')
    #     sentences_refined.append(sentence)

    sentences = [Sentence(sentence=s) for s in sentences]
    print(sentences[0].sentence)
    corpus_session.add_all(sentences)
    corpus_session.commit()
    print(f'book: {file_name}, sentences: {len(sentences)} added')

corpus_session.commit()
corpus_session.close()



