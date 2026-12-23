// The host-only entry points, identical in both libraries.
int rc_firstorder(double* v, long n, double* counts, int L, double shift, double vol, double* out) {
  std::sort(v, v + n);
  rc::firstorder(rc::make_arr(v), (int)n, rc::make_arr(counts), L, shift, vol, nullptr, rc::make_arr(out));
  return 0;
}
int rc_shape3d(const unsigned char* m, int nz, int ny, int nx, const double* sp, double* out) {
  rc::shape3d(m, nz, ny, nx, sp, out);
  return 0;
}
int rc_shape2d(const unsigned char* m, int ny, int nx, const double* sp, double* out) {
  rc::shape2d(m, ny, nx, sp, out);
  return 0;
}
