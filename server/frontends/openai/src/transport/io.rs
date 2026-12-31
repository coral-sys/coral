//! **A socket whose writes time out**: when a client does not take a write for the configured time,
//! the write fails. hyper then closes the connection and drops the reply, which drops the request's
//! stream, and the engine frees the request. Reads pass through; the request head and body have
//! their own timeouts.

use std::future::Future;
use std::io;
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Duration;

use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::net::TcpStream;
use tokio::time::{sleep, Sleep};

/// A TCP stream whose stalled writes fail after `limit`.
#[derive(Debug)]
pub struct WriteTimeout {
    io: TcpStream,
    limit: Duration,
    /// Runs while a write waits for the client; cleared once a write or a flush completes.
    timer: Option<Pin<Box<Sleep>>>,
}

impl WriteTimeout {
    /// The accepted socket `io`, whose writes fail once one has waited `limit`. It sends each write
    /// at once (`TCP_NODELAY`). A token's event is smaller than a packet, and by default the kernel
    /// holds a small write until the client acknowledges the one before it, which a client may put
    /// off for 40 ms. An error means that the client is gone.
    pub fn new(io: TcpStream, limit: Duration) -> io::Result<Self> {
        io.set_nodelay(true)?;
        Ok(WriteTimeout {
            io,
            limit,
            timer: None,
        })
    }

    /// Whether a write that returned `Pending` has now waited `limit`. The first call for a wait
    /// starts the timer.
    fn stalled(&mut self, cx: &mut Context<'_>) -> bool {
        let limit = self.limit;
        let timer = self.timer.get_or_insert_with(|| Box::pin(sleep(limit)));
        timer.as_mut().poll(cx).is_ready()
    }

    /// The result `r` of a write attempt, or an error once the client has taken nothing for
    /// `limit`.
    fn timed<T>(&mut self, cx: &mut Context<'_>, r: Poll<io::Result<T>>) -> Poll<io::Result<T>> {
        match r {
            Poll::Ready(r) => {
                self.timer = None;
                Poll::Ready(r)
            }
            Poll::Pending if self.stalled(cx) => Poll::Ready(Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "the client stopped reading",
            ))),
            Poll::Pending => Poll::Pending,
        }
    }
}

impl AsyncRead for WriteTimeout {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        Pin::new(&mut self.get_mut().io).poll_read(cx, buf)
    }
}

impl AsyncWrite for WriteTimeout {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        let this = self.get_mut();
        let r = Pin::new(&mut this.io).poll_write(cx, buf);
        this.timed(cx, r)
    }

    fn poll_write_vectored(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[io::IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        let this = self.get_mut();
        let r = Pin::new(&mut this.io).poll_write_vectored(cx, bufs);
        this.timed(cx, r)
    }

    fn is_write_vectored(&self) -> bool {
        self.io.is_write_vectored()
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        let this = self.get_mut();
        let r = Pin::new(&mut this.io).poll_flush(cx);
        this.timed(cx, r)
    }

    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.get_mut().io).poll_shutdown(cx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **An accepted socket sends small writes at once.** Control: before it is wrapped, the socket
    /// does not (`before`).
    #[test]
    fn an_accepted_socket_has_nodelay() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_io()
            .enable_time()
            .build()
            .expect("runtime");
        rt.block_on(async {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
                .await
                .expect("bind");
            let addr = listener.local_addr().expect("address");
            let _client = TcpStream::connect(addr).await.expect("connect");
            let (sock, _) = listener.accept().await.expect("accept");
            let before = sock.nodelay().expect("the option");
            let io = WriteTimeout::new(sock, Duration::from_secs(1)).expect("the client is there");
            assert_eq!(
                (before, io.io.nodelay().expect("the option")),
                (false, true)
            );
        });
    }
}
