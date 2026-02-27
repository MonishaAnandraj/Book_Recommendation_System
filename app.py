from flask import Flask, render_template, request, send_file
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from difflib import get_close_matches
import io

app = Flask(__name__)
app.secret_key = "book_recommender_secret"

# -------------------------------
# Load CSV files
# -------------------------------
books = pd.read_csv(
    "BX-Books.csv",
    encoding="ISO-8859-1",
    sep=";",
    on_bad_lines="skip",
    low_memory=False
)

ratings = pd.read_csv(
    "BX-Book-Ratings.csv",
    encoding="ISO-8859-1",
    sep=";",
    on_bad_lines="skip",
    low_memory=False
)

users = pd.read_csv(
    "BX-Users.csv",
    encoding="ISO-8859-1",
    sep=";",
    on_bad_lines="skip",
    low_memory=False
)


books.fillna('', inplace=True)

# -------------------------------
# Create User-Book Matrix
# -------------------------------
# Merge ratings with books
data = pd.merge(ratings, books, on="ISBN")

# Keep users who rated at least 50 books
active_users = data['User-ID'].value_counts()
active_users = active_users[active_users >= 50].index
data = data[data['User-ID'].isin(active_users)]

# Keep books that have at least 50 ratings
popular_books = data['Book-Title'].value_counts()
popular_books = popular_books[popular_books >= 50].index
data = data[data['Book-Title'].isin(popular_books)]

# Now pivot (this will be small and safe)
user_book_matrix = data.pivot_table(
    index='User-ID',
    columns='Book-Title',
    values='Book-Rating'
).fillna(0)


model = NearestNeighbors(metric='cosine', algorithm='brute')
model.fit(user_book_matrix.T)

# -------------------------------
# Recommendation with Pagination
# -------------------------------
def get_recommendations_page(book_title, page=1, per_page=20):
    titles = user_book_matrix.columns.tolist()
    match = get_close_matches(book_title, titles, n=1, cutoff=0.6)
    if not match:
        return [], "", 0, 0

    book_title_corrected = match[0]
    book_index = user_book_matrix.columns.get_loc(book_title_corrected)

    distances, indices = model.kneighbors(
        [user_book_matrix.T.iloc[book_index]],
        n_neighbors=100
    )

    rec_titles = [user_book_matrix.columns[i] for i in indices[0] if user_book_matrix.columns[i] != book_title_corrected]

    start = (page - 1) * per_page
    end = page * per_page

    page_titles = rec_titles[start:end]

    recs = []
    for title in page_titles:
        row = books[books['Book-Title'] == title].iloc[0]

        # Best image
        if row['Image-URL-L']:
            image = row['Image-URL-L']
        elif row['Image-URL-M']:
            image = row['Image-URL-M']
        else:
            image = row['Image-URL-S']

        recs.append({
            "title": row['Book-Title'],
            "author": row['Book-Author'],
            "publisher": row['Publisher'],
            "isbn": row['ISBN'],
            "year": row['Year-Of-Publication'],
            "image": image
        })

    total_pages = (len(rec_titles) + per_page - 1) // per_page

    return recs, book_title_corrected, len(rec_titles), total_pages


# -------------------------------
# Excel Download → ONLY 20 BOOKS
# -------------------------------
def download_current_page_excel(book_title, page, per_page=20):
    recs, corrected, total, total_pages = get_recommendations_page(book_title, page, per_page)
    if not recs:
        return None

    df = pd.DataFrame(recs)
    df.rename(columns={
        "title": "Book Title",
        "author": "Author",
        "publisher": "Publisher",
        "isbn": "ISBN",
        "year": "Year",
        "image": "Image URL"
    }, inplace=True)

    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
        df.to_excel(writer, index=False, sheet_name="Recommendations")

    output.seek(0)
    return output


# -------------------------------
# Routes
# -------------------------------
@app.route('/', methods=['GET', 'POST'])
def index():
    page = request.args.get('page', 1, type=int)
    per_page = 20

    book_input = ""
    recommendations = []
    total_pages = 0
    total_recs = 0
    corrected = ""

    if request.method == "POST":
        book_input = request.form['book']
    else:
        book_input = request.args.get('book', '')

    if book_input:
        recommendations, corrected, total_recs, total_pages = get_recommendations_page(book_input, page, per_page)

    return render_template(
        "index.html",
        book_input=book_input,
        recommendations=recommendations,
        page=page,
        total_pages=total_pages,
        book_title_corrected=corrected,
        total_recs_count=total_recs
    )


@app.route('/download')
def download():
    book = request.args.get('book')
    page = request.args.get('page', 1, type=int)

    output = download_current_page_excel(book, page)
    if output:
        return send_file(
            output,
            as_attachment=True,
            download_name=f"{book}_page_{page}_recommendations.xlsx",
            mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )
    return "No data to download"


if __name__ == "__main__":
    app.run(debug=True)
