const HandyHand = ({
  width,
  height,
  className,
}: {
  width?: number | string;
  height?: number | string;
  className?: string;
}) => (
  <svg
    width={width || 24}
    height={height || 24}
    viewBox="0 0 24 24"
    fill="none"
    className={className || "text-text"}
    xmlns="http://www.w3.org/2000/svg"
    aria-hidden="true"
  >
    <rect
      x="3.5"
      y="8.5"
      width="3.6"
      height="7"
      rx="1.8"
      fill="currentColor"
      opacity="0.72"
    />
    <rect
      x="10.2"
      y="3.5"
      width="3.6"
      height="17"
      rx="1.8"
      fill="currentColor"
    />
    <rect
      x="16.9"
      y="6.5"
      width="3.6"
      height="11"
      rx="1.8"
      fill="currentColor"
      opacity="0.86"
    />
  </svg>
);

export default HandyHand;
