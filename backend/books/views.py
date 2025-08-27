
from rest_framework import generics
from django.db.models import Q
from .models import Book, Category
from .serializers import BookSerializer, CategorySerializer
from rest_framework.decorators import api_view, permission_classes
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response
from books.models import Book
from accounts.models import BookmarkedBook, ReadingHistory
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

# ---------------- Category API ----------------
@api_view(['GET'])
def get_categories(request):
    categories = Category.objects.all().order_by('name')
    serializer = CategorySerializer(categories, many=True)
    return Response(serializer.data)


# ---------------- Book List API ----------------
@api_view(['GET'])
def get_books(request):
    search = request.GET.get("search", "")
    category = request.GET.get("category", "All")
    sort = request.GET.get("sort", "az")

    books = Book.objects.all()

    if category and category != "All":
        books = books.filter(category__name__iexact=category)

    if search:
        books = books.filter(
            Q(title__icontains=search) | Q(author__icontains=search)
        )

    if sort == "az":
        books = books.order_by("title")
    elif sort == "za":
        books = books.order_by("-title")
    elif sort == "newest":
        books = books.order_by("-uploaded_at")
    elif sort == "oldest":
        books = books.order_by("uploaded_at")

    serializer = BookSerializer(books, many=True, context={'request': request})
    return Response(serializer.data)


# ---------------- Book Detail API ----------------
@api_view(['GET'])
def get_book_detail(request, pk):
    try:
        book = Book.objects.get(pk=pk)
    except Book.DoesNotExist:
        return Response({'error': 'Book not found'}, status=404)
    serializer = BookSerializer(book, context={'request': request})
    return Response(serializer.data)


# ---------------- Optional Generic View ----------------
class BookListView(generics.ListAPIView):
    serializer_class = BookSerializer

    def get_queryset(self):
        return Book.objects.all()

    def get_serializer_context(self):
        return {'request': self.request}


# ---------------- KNN Recommendations ----------------
@api_view(["GET"])
@permission_classes([IsAuthenticated])
def knn_recommendations(request):
    user = request.user
    TOP_N = 4

    bookmarked_ids = list(BookmarkedBook.objects.filter(user=user).values_list("book__id", flat=True))
    completed_ids = list(ReadingHistory.objects.filter(user=user).values_list("book__id", flat=True))
    interacted_ids = set(bookmarked_ids) | set(completed_ids)

    all_books = list(Book.objects.all())

    if not interacted_ids:
        newest = Book.objects.all().order_by("uploaded_at")[:TOP_N]
        return Response(BookSerializer(newest, many=True, context={"request": request}).data)

    corpus = [f"{b.title} {b.author} {b.category.name}" for b in all_books]

    vectorizer = TfidfVectorizer(stop_words="english")
    X = vectorizer.fit_transform(corpus)

    from sklearn.neighbors import NearestNeighbors
    knn = NearestNeighbors(n_neighbors=TOP_N+1, metric="cosine")
    knn.fit(X)

    interacted_indices = [i for i, b in enumerate(all_books) if b.id in interacted_ids]

    recommended_indices = set()
    for idx in interacted_indices:
        distances, neighbors = knn.kneighbors(X[idx], n_neighbors=TOP_N+1)
        for n in neighbors[0]:
            if n != idx:
                if all_books[n].id not in interacted_ids:
                    recommended_indices.add(n)

    rec_books = [all_books[i] for i in list(recommended_indices)[:TOP_N]]

    if len(rec_books) < TOP_N:
        extra = Book.objects.exclude(id__in=interacted_ids).order_by("uploaded_at")[: (TOP_N - len(rec_books))]
        rec_books.extend(extra)

    serializer = BookSerializer(rec_books, many=True, context={"request": request})
    return Response(serializer.data)


# ---------------- Add Book (Admin only) ----------------
from rest_framework.decorators import api_view, permission_classes, parser_classes
from rest_framework.permissions import IsAuthenticated, IsAdminUser
from rest_framework.parsers import MultiPartParser, FormParser

@api_view(['POST'])
@permission_classes([IsAuthenticated, IsAdminUser])
@parser_classes([MultiPartParser, FormParser])
def add_book(request):
    serializer = BookSerializer(data=request.data, context={"request": request})
    if serializer.is_valid():
        serializer.save()
        return Response(serializer.data, status=201)
    return Response(serializer.errors, status=400)
